'use strict';
/**
 * Gym-style Snake environment (no timers, no canvas, no DOM).
 *
 * Rules mirror snake.js: grid walls are deadly, body is deadly, the tail cell
 * may be entered when not eating, win when the board is full.
 * Everything runs in GRID coordinates (cell indices), not pixels.
 *
 * API (like Gymnasium):
 *   const env = new SnakeEnv({ cols: 25, rows: 25, seed: 1 });
 *   let obs = env.reset();                       // Float32Array(OBS_DIM)
 *   const { obs, reward, done, info } = env.step(action);
 *   // action: 0 = STRAIGHT, 1 = turn LEFT, 2 = turn RIGHT  (relative to heading)
 *   // when done, obs is null: call reset().
 *
 * This file has no Node-only code, so the browser can load it later with a
 * <script> tag to build the exact same observations from the live game.
 */

// Directions in clockwise order, canvas coordinates (y grows downward).
const DIR4 = [[0, -1], [1, 0], [0, 1], [-1, 0]];
const DIR_NAMES = ['UP', 'RIGHT', 'DOWN', 'LEFT'];
const DIR8 = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];
const ACTIONS = ['STRAIGHT', 'LEFT', 'RIGHT'];

const N_RAYS = 8;
// 8 rays * (wall, body, food) + food(fwd,right) + length
// + 3 moves * (dead-end load) + hunger + 3 moves * (apple reachable after move)
const OBS_DIM = N_RAYS * 3 + 2 + 1 + 3 * 3 + 3 + 1 + 3;   // 43
const APPLE_BASE = 40; 
const HUNGER_IDX = 39;          // sinceFood / starvation limit, 0..1
const RELAX_FITS = 0.25;        // above this, the "fits" tier is dropped
const RELAX_TAIL = 0.7;         // above this, any non-fatal move is allowed (desperation)

// observation indices used by the action mask (per action: straight, left, right)
const AREA_IDX = [27, 30, 33];   // reachable-area fraction (0 if immediate crash)
const FIT_IDX  = [28, 31, 34];   // min(1, reachable area / snake length after the move)
const TAIL_IDX = [29, 32, 35];   // tail-reachable flag
const DEAD_BASE = 36;            // 36..38: dead-end load per action

function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
        a = (a + 0x6D2B79F5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** convert (current absolute direction name, relative action) -> new absolute direction name */
function actionToDirectionName(currentDirName, action) {
    const d = DIR_NAMES.indexOf(currentDirName);
    const nd = action === 1 ? (d + 3) & 3 : action === 2 ? (d + 1) & 3 : d;
    return DIR_NAMES[nd];
}

/**
 * masks logits in place. only the best available tier of moves is kept:
 *   tier 3: tail still reachable AND the reachable region can hold the snake (fits = 1)
 *   tier 2: tail still reachable
 *   tier 1: any non-fatal move
 *   tier 0: nothing is non-fatal -> logits untouched (the snake is dead anyway)
 * browser game and any diagnostics must call this before taking the argmax.
 */
function maskLogits(obs, logits) {
    const h = obs[HUNGER_IDX];
    const level = a =>
        obs[TAIL_IDX[a]] > 0.5 ? (h < RELAX_FITS && obs[FIT_IDX[a]] >= 0.999 ? 3 : 2)
        : obs[AREA_IDX[a]] > 0 ? (h < RELAX_TAIL ? 1 : 2)
        : 0;
    let tier = 0;
    for (let a = 0; a < 3; a++) tier = Math.max(tier, level(a));
    if (tier === 0) return;
    for (let a = 0; a < 3; a++) if (level(a) < tier) logits[a] = -1e9;
}

/** detects a repeated board state (same head, tail, length, food, heading), inference-time only. */
class LoopGuard {
    constructor(limit = 2) { this.limit = limit; this.seen = new Map(); }
    reset() { this.seen.clear(); }
    repeated(env) {
        const s = env.snake;
        const key = `${s[0]},${s[s.length - 1]},${s.length},${env.food},${env.dir}`;
        const c = (this.seen.get(key) || 0) + 1;
        this.seen.set(key, c);
        if (this.seen.size > 200000) this.seen.clear();
        return c > this.limit;
    }
}

/** uniform random choice among the moves the mask allows */
function randomAllowed(obs, rng = Math.random) {
    const l = [0, 0, 0];
    maskLogits(obs, l);
    const ok = [0, 1, 2].filter(a => l[a] > -1e8);
    return ok[Math.floor(rng() * ok.length)];
}

function hungerFromConfig(cfg = {}) {
    return { hungerBase: cfg.hungerBase ?? 100, hungerPerSegment: cfg.hungerPerSegment ?? 4 };
}


class SnakeEnv {
    constructor(opts = {}) {
        this.cols = opts.cols ?? 25;
        this.rows = opts.rows ?? 25;
        this.rewardFood = opts.rewardFood ?? 1.0;
        this.rewardDeath = opts.rewardDeath ?? -1.0;
        this.rewardWin = opts.rewardWin ?? 10;         // extra reward for filling the board
        this.shaping = opts.shaping ?? 0.01;          // reward per cell moved closer to food, previously tried 0.02
        this.hungerBase = opts.hungerBase ?? 100;      // max steps without food = base + perSegment * length
        this.hungerPerSegment = opts.hungerPerSegment ?? 4;
        this.rng = mulberry32(opts.seed ?? 1);

        const n = this.cols * this.rows;
        this.grid = new Uint8Array(n);       // 1 = snake occupies the cell
        this.queue = new Int32Array(n);      // BFS scratch
        this.seen = new Int32Array(n);       // BFS visited stamps
        this.stamp = 0;
        this.bodyIdx = new Int32Array(n);    // body index (head = 0) of each occupied cell
        this.etaSeen = new Int32Array(n);    // visited stamps for _appleEta
        this.etaWait = new Int32Array(n);    // "parked in a wait bucket" stamps
        this.etaNext = new Int32Array(n);    // linked list inside wait buckets
        this.etaHead = new Int32Array(n + 2);
        this.etaA = new Int32Array(n);       // frontier buffers
        this.etaB = new Int32Array(n);
        this.stamp2 = 0;
        this.loopPenalty = opts.loopPenalty ?? 0;
        this.visits = new Map();
        this.appleIn = [0, 0, 0];

        this.obsDim = OBS_DIM;
        this.nActions = ACTIONS.length;
        this.reset();
    }

    reset() {
        this.grid.fill(0);
        // same starting position as the game: head at x=2, body at x=1,0, row 0, heading RIGHT.
        this.snake = [2, 1, 0];                // cell indices, head first
        for (const c of this.snake) this.grid[c] = 1;
        this.dir = 1;                          // index into DIR4 (RIGHT)
        this.score = 0;
        this.steps = 0;
        this.sinceFood = 0;
        this.done = false;
        this.food = this._placeFood();
        this.visits.clear();
        return this.observe();
    }

    step(action) {
        if (this.done) throw new Error('step() on finished episode; call reset()');
        if (action === 1) this.dir = (this.dir + 3) & 3;
        else if (action === 2) this.dir = (this.dir + 1) & 3;

        const cols = this.cols, rows = this.rows;
        const head = this.snake[0];
        const hx = head % cols, hy = (head / cols) | 0;
        const nx = hx + DIR4[this.dir][0], ny = hy + DIR4[this.dir][1];
        this.steps++;
        this.sinceFood++;

        if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) {
            return this._end(this.rewardDeath, 'wall');
        }

        const ni = ny * cols + nx;
        const ate = ni === this.food;
        const fx = this.food % cols, fy = (this.food / cols) | 0;
        const prevDist = Math.abs(fx - hx) + Math.abs(fy - hy);

        // when not eating the tail moves away first, so entering the old tail cell is legal
        if (!ate) {
            const tail = this.snake.pop();
            this.grid[tail] = 0;
        }
        if (this.grid[ni]) return this._end(this.rewardDeath, 'self');

        const newDist = Math.abs(fx - nx) + Math.abs(fy - ny);
        this.snake.unshift(ni);
        this.grid[ni] = 1;
        let rew = this.shaping * (prevDist - newDist);

        if (ate) {
            this.score++;
            this.sinceFood = 0;
            this.food = this._placeFood();
            if (this.food < 0) return this._end(rew + this.rewardFood + this.rewardWin, 'won');
            this.visits.clear();
            return { obs: this.observe(), reward: rew + this.rewardFood, done: false, info: {} };
        }

        if (this.loopPenalty > 0) {
            const key = (ni * cols * rows + this.snake[this.snake.length - 1]) * 4 + this.dir;
            const c = (this.visits.get(key) || 0) + 1;
            this.visits.set(key, c);
            if (c >= 2) rew -= this.loopPenalty;
        }
        if (this.isStarving()) {
            return this._end(this.rewardDeath, 'starved');
        }
        return { obs: this.observe(), reward: rew, done: false, info: {} };
    }

    starvationLimit(len = this.snake.length) { return this.hungerBase + this.hungerPerSegment * len; }
    isStarving() { return this.sinceFood > this.starvationLimit(); }

    _end(reward, reason) {
        this.done = true;
        return { obs: null, reward, done: true, info: { reason, score: this.score, steps: this.steps } };
    }

    _placeFood() {
        const n = this.cols * this.rows;
        const free = n - this.snake.length;
        if (free <= 0) return -1;
        let k = Math.floor(this.rng() * free);
        for (let i = 0; i < n; i++) {
            if (!this.grid[i]) {
                if (k === 0) return i;
                k--;
            }
        }
        return -1;
    }

    /**
     * count cells reachable from `start`. `freeTail` is a body cell that counts as free
     * (the tail, if it is about to move); pass -1 when no body cell is about to free up
     * 
     * reachable cells are left in this.queue[0..count-1], with start at index 0
     */
    _flood(start, freeTail) {
        const { cols, rows, grid, queue, seen } = this;
        const stamp = ++this.stamp;
        let qh = 0, qt = 0;
        queue[qt++] = start;
        seen[start] = stamp;
        while (qh < qt) {
            const c = queue[qh++];
            const x = c % cols, y = (c / cols) | 0;
            let m;
            if (x > 0) { m = c - 1; if (seen[m] !== stamp && (!grid[m] || m === freeTail)) { seen[m] = stamp; queue[qt++] = m; } }
            if (x < cols - 1) { m = c + 1; if (seen[m] !== stamp && (!grid[m] || m === freeTail)) { seen[m] = stamp; queue[qt++] = m; } }
            if (y > 0) { m = c - cols; if (seen[m] !== stamp && (!grid[m] || m === freeTail)) { seen[m] = stamp; queue[qt++] = m; } }
            if (y < rows - 1) { m = c + cols; if (seen[m] !== stamp && (!grid[m] || m === freeTail)) { seen[m] = stamp; queue[qt++] = m; } }
        }
        return qt;
    }

    /** after a _flood(), true if the flooded region touches a neighbour of `cell` (the post-move tail) */
    _regionTouches(cell) {
        const { cols, rows, seen, stamp } = this;
        const x = cell % cols, y = (cell / cols) | 0;
        return (x > 0        && seen[cell - 1]    === stamp) ||
            (x < cols - 1 && seen[cell + 1]    === stamp) ||
            (y > 0        && seen[cell - cols] === stamp) ||
            (y < rows - 1 && seen[cell + cols] === stamp);
    }

    /**
     * Earliest number of moves (after a non-eating move whose new head cell is `start`) until the head
     * can step onto the apple, if it may wait for body cells to be vacated. A body cell with old index i
     * can be entered at arrival time t >= L-1-i. Returns -1 if never reached within the horizon.
     * Requires this.bodyIdx to be filled for the current snake (done at the top of observe())
     */
    _appleEta(start) {
        const { cols, rows, grid, bodyIdx, etaSeen, etaWait, etaNext, etaHead } = this;
        const L = this.snake.length, food = this.food;
        const stamp = ++this.stamp2;
        let cur = this.etaA, nxt = this.etaB;
        let nc = 0, nn = 0, pending = 0;
        etaHead.fill(-1, 0, L + 1);
        cur[nc++] = start; etaSeen[start] = stamp;
        if (start === food) return 0;

        for (let t = 0; nc > 0 || pending > 0; t++) {
            // release cells whose free time is exactly t
            if (t < L) {
                for (let m = etaHead[t]; m !== -1; m = etaNext[m]) {
                    pending--;
                    if (etaSeen[m] !== stamp) {
                        etaSeen[m] = stamp; cur[nc++] = m;
                        if (m === food) return t;
                    }
                }
            }
            nn = 0;
            for (let k = 0; k < nc; k++) {
                const c = cur[k];
                const x = c % cols, y = (c / cols) | 0;
                for (let d = 0; d < 4; d++) {
                    let m;
                    if (d === 0) { if (x === 0) continue; m = c - 1; }
                    else if (d === 1) { if (x === cols - 1) continue; m = c + 1; }
                    else if (d === 2) { if (y === 0) continue; m = c - cols; }
                    else { if (y === rows - 1) continue; m = c + cols; }
                    if (etaSeen[m] === stamp) continue;
                    const f = grid[m] ? L - 1 - bodyIdx[m] : 0;       // time this cell becomes enterable
                    if (f <= t + 1) {
                        etaSeen[m] = stamp; nxt[nn++] = m;
                        if (m === food) return t + 1;
                    } else if (etaWait[m] !== stamp) {                // park it until time f
                        etaWait[m] = stamp;
                        etaNext[m] = etaHead[f]; etaHead[f] = m;
                        pending++;
                    }
                }
            }
            const tmp = cur; cur = nxt; nxt = tmp; nc = nn;
        }
        return -1;
    }

    snapshot() {
        return { snake: this.snake.slice(), dir: this.dir, food: this.food, score: this.score };
    }

    restore(s) {
        this.visits.clear();
        this.grid.fill(0);
        this.snake = s.snake.slice();
        for (const c of this.snake) this.grid[c] = 1;
        this.dir = s.dir; this.food = s.food; this.score = s.score;
        this.steps = 0; this.sinceFood = 0; this.done = false;
        return this.observe();
    }

    /**
     * Egocentric observation (everything is relative to the snake's heading, so
     * the policy never needs to learn "up/down/left/right" separately).
     * Layout (OBS_DIM = 39):
     *   [0..23]  8 rays (fwd, fwd-right, right, back-right, back, back-left, left, fwd-left),
     *            each: 1/dist-to-wall, 1/dist-to-body (0 if none), food-on-ray (0/1)
     *   [24,25]  food offset in heading frame: (forward, right) / max(cols, rows)
     *   [26]     snake length / board cells
     *   [27..35] for each action (straight, left, right), 3 values per action:
     *              reachable-area / free-cells,
     *              min(1, reachable-area / snake-length after the move),
     *              tail-reachable flag (1 if the reachable region touches the post-move tail)
     *            (all 0 if the move is an immediate crash)
     *            When the move eats, the tail does not advance, so it is not treated as free.
     *   [36..38] for each action (straight, left, right): min(1, dead-end cells in the reachable region / 10)
     *            (a dead end is a free cell with at most one free neighbour)
     *    [39]     hunger: steps since food / starvation limit (0..1)
     *   [40..42] distance to apple
     */
    observe() {
        const { cols, rows, grid, snake } = this;
        const o = new Float32Array(OBS_DIM);
        this.appleIn.fill(0);
        const head = snake[0];
        const hx = head % cols, hy = (head / cols) | 0;
        const fxCell = this.food % cols, fyCell = (this.food / cols) | 0;
        const h8 = this.dir * 2;

        let p = 0;

        for (let k = 0; k < N_RAYS; k++) {
            const [dx, dy] = DIR8[(h8 + k) & 7];
            let x = hx, y = hy, d = 0, bodyD = 0, foodSeen = 0;
            for (;;) {
                x += dx; y += dy; d++;
                if (x < 0 || x >= cols || y < 0 || y >= rows) break;
                const i = y * cols + x;
                if (!bodyD && grid[i]) bodyD = d;
                if (!foodSeen && i === this.food) foodSeen = 1;
            }
            o[p++] = 1 / d;
            o[p++] = bodyD ? 1 / bodyD : 0;
            o[p++] = foodSeen;
        }

        const [hdx, hdy] = DIR4[this.dir];
        const relx = fxCell - hx, rely = fyCell - hy;
        const scale = Math.max(cols, rows);
        o[p++] = (relx * hdx + rely * hdy) / scale;      // forward component
        o[p++] = (relx * -hdy + rely * hdx) / scale;     // right component
        o[p++] = snake.length / (cols * rows);

        const tail = snake[snake.length - 1];
        const newTail = snake[snake.length - 2];          // tail after a non-eating move
        const freeCells = cols * rows - snake.length + 1;
        for (let i = 0; i < snake.length; i++) this.bodyIdx[snake[i]] = i;
        for (let a = 0; a < 3; a++) {
            const nd = a === 0 ? this.dir : a === 1 ? (this.dir + 3) & 3 : (this.dir + 1) & 3;
            const nx = hx + DIR4[nd][0], ny = hy + DIR4[nd][1];
            if (nx < 0 || nx >= cols || ny < 0 || ny >= rows) { p += 3; continue; }
            const ni = ny * cols + nx;
            if (grid[ni] && ni !== tail) { p += 3; continue; }

            const eats = ni === this.food;
            const freeTail = eats ? -1 : tail;            // when eating, the tail stays put (still body)
            const area = this._flood(ni, freeTail);
            this.appleIn[a] = this.seen[this.food] === this.stamp ? 1 : 0;

            let dead = 0;
            for (let k = 1; k < area; k++) {              // k = 0 is the cell the head moves into
                const c = this.queue[k];
                const x = c % cols, y = (c / cols) | 0;
                let deg = 0, m;
                if (x > 0)        { m = c - 1;    if (!grid[m] || m === freeTail) deg++; }
                if (x < cols - 1) { m = c + 1;    if (!grid[m] || m === freeTail) deg++; }
                if (y > 0)        { m = c - cols; if (!grid[m] || m === freeTail) deg++; }
                if (y < rows - 1) { m = c + cols; if (!grid[m] || m === freeTail) deg++; }
                if (deg <= 1) dead++;
            }
            o[DEAD_BASE + a] = Math.min(1, dead / 10);
            const T = eats ? 0 : this._appleEta(ni);
            o[APPLE_BASE + a] = T < 0 ? 1 : T / (T + 50);

            o[p++] = area / freeCells;
            o[p++] = Math.min(1, area / (snake.length + (eats ? 1 : 0)));
            o[p++] = this._regionTouches(eats ? tail : newTail) ? 1 : 0;
        }
        o[HUNGER_IDX] = Math.min(1, this.sinceFood / this.starvationLimit());
        return o;
    }

    toAscii() {
        const { cols, rows, grid } = this;
        const lines = [];
        for (let y = 0; y < rows; y++) {
            let s = '';
            for (let x = 0; x < cols; x++) {
                const i = y * cols + x;
                s += i === this.snake[0] ? 'O' : grid[i] ? 'o' : i === this.food ? '*' : '.';
            }
            lines.push(s);
        }
        return lines.join('\n');
    }
}

const rangeBy = (start, n, step) => Array.from({ length: n }, (_, i) => start + i * step);
const OBS_GROUPS = {
    rayWall: rangeBy(0, 8, 3), rayBody: rangeBy(1, 8, 3), rayFood: rangeBy(2, 8, 3),
    foodDir: [24, 25], length: [26], area: [27, 30, 33], fits: [28, 31, 34],
    tailFlag: [29, 32, 35], deadEnds: [36, 37, 38], hunger: [39], appleEta: [40, 41, 42]
};
/** "hunger,length,deadEnds" -> sorted list of input indices (throws on a typo) */
function inputMaskIndices(spec) {
    const idx = [];
    for (const name of String(spec || '').split(',').map(s => s.trim()).filter(Boolean)) {
        if (!OBS_GROUPS[name]) throw new Error('Unknown input group: ' + name + ' (valid: ' + Object.keys(OBS_GROUPS).join(', ') + ')');
        idx.push(...OBS_GROUPS[name]);
    }
    return idx.sort((x, y) => x - y);
}
/** copy of obs with the masked inputs zeroed, written into buf. with no mask, returns obs itself. */
function maskedCopy(obs, idx, buf) {
    if (!idx || idx.length === 0) return obs;
    buf.set(obs);
    for (const i of idx) buf[i] = 0;
    return buf;
}

const snakeEnvExports = {
    SnakeEnv, OBS_DIM, ACTIONS, DIR_NAMES, APPLE_BASE, HUNGER_IDX, maskLogits, mulberry32, actionToDirectionName,
    AREA_IDX, FIT_IDX, TAIL_IDX, LoopGuard, randomAllowed, hungerFromConfig, OBS_GROUPS, inputMaskIndices, maskedCopy,
};

if (typeof module !== 'undefined' && module.exports) module.exports = snakeEnvExports;
else globalThis.SnakeEnvLib = snakeEnvExports;