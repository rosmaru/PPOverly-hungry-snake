'use strict';
(function () {
/**
 * Tail-safety mask + BFS pathfinder handover.
 *
 *   mask       = always on: blocks moves after which the head could no longer reach its own tail.
 *   pathfinder = BFS search that replaces PPO's choice once the snake is hungry, loops, or gets long.
 *                It chases the apple along a tail-safe route, else loiters. The handover ends at the
 *                next apple, except above bfsLenFrac of the board, where it re-triggers immediately.
 */
const SnakeEnvLib = (typeof module !== 'undefined' && module.exports) ? require('./snake_env') : globalThis.SnakeEnvLib;
const { AREA_IDX, TAIL_IDX, HUNGER_IDX } = SnakeEnvLib;

/** Cell next to `cell` in direction 0 = left, 1 = right, 2 = up, 3 = down
 * -1 if that is off the board */
function neighborCell(cell, direction, cols, rows) {
    const x = cell % cols, y = (cell / cols) | 0;
    if (direction === 0) return x > 0 ? cell - 1 : -1;
    if (direction === 1) return x < cols - 1 ? cell + 1 : -1;
    if (direction === 2) return y > 0 ? cell - cols : -1;
    return y < rows - 1 ? cell + cols : -1;
}

class TailSafety {
    constructor(opts = {}) {
        this.bfsHunger = opts.bfsHunger ?? 0.35;     // hand over to the BFS above this hunger (0 = controller always)
        this.loopLimit = opts.loopLimit ?? 2;        // ...or after this many repeats of one board state
        this.preferApple = opts.preferApple ?? true; // among tail-safe moves, prefer ones keeping the apple reachable
        this.seen = new Map();                       // board-state key -> times seen since the last apple
        this.handedOver = false;                        // true once the BFS has taken over
        this.lastSince = 0;                          // sinceFood at the previous call (a drop means an apple was eaten)
        this.lastMode = 'policy';                    // 'policy' | 'chasing' | 'loitering', read by the game's decision ring
        this.steps = 0; this.bfsSteps = 0;           // total moves / moves chosen by the BFS (bench.js reports the ratio)
        this.allocatedCells = 0;                     // board size the scratch arrays were built for
        this._m = new Uint8Array(3);                 // scratch mask used by applyLogits
        this.bfsLenFrac = opts.bfsLenFrac ?? 0.6;    // ...or once the snake covers this fraction of the board
        this.rng = SnakeEnvLib.mulberry32(opts.seed ?? 1);
        this.chaseOrders = opts.chaseOrders ?? 8;     // 1 = old single-path chase 
        this.randLoiter = opts.randLoiter ?? true;    // false = old deterministic loiter 
        this.loiterMode = opts.loiterMode ?? 'far';   // 'far' | 'pocket' | 'approach' | 'tidy'
        this.tidy = opts.tidy ?? 0;        // chase score = path length + tidy * stranded cells (0 = old behaviour)
        this.lastStrand = 0;               // stranded cells measured by the latest _virtualSafe call
    }

    reset() { this.seen.clear(); this.handedOver = false; this.lastSince = 0; }

    /** builds the reusable search buffers the first time (or whenever the board size changes). */
    _alloc(cellCount) {
        if (this.allocatedCells === cellCount) return;
        this.allocatedCells = cellCount;
        this.stampCounter = 0;                                   // every search gets a fresh stamp instead of clearing arrays
        this.visitedStamp = new Int32Array(cellCount);           // cell was reached by the current search if == stamp
        this.virtualBodyStamp = new Int32Array(cellCount);       // cell is part of the virtual snake if == stamp
        this.bodyIndexOfCell = new Int32Array(cellCount);        // body index (head = 0) of each snake cell
        this.parentCell = new Int32Array(cellCount);             // BFS parent, used to rebuild the path
        this.distanceFromTail = new Int32Array(cellCount);       // steps from the tail through free cells
        this.queueA = new Int32Array(cellCount);
        this.queueB = new Int32Array(cellCount);
        this.path = new Int32Array(cellCount);                   // cells of the chase route, ending on the apple
        this.virtualBody = new Int32Array(cellCount + 2);        // snake cells after following the route
    }

    /** cell reached by action, or -1 if it is an immediate crash */
    _cellAfter(env, action) {
        const { cols, rows, grid, snake } = env;
        const newHeading = action === 0 ? env.dir : action === 1 ? (env.dir + 3) & 3 : (env.dir + 1) & 3;
        const head = snake[0];
        const headX = head % cols, headY = (head / cols) | 0;
        const step = [[0, -1], [1, 0], [0, 1], [-1, 0]][newHeading];
        const x = headX + step[0], y = headY + step[1];
        if (x < 0 || x >= cols || y < 0 || y >= rows) return -1;
        const nextCell = y * cols + x;
        if (grid[nextCell] && nextCell !== snake[snake.length - 1]) return -1;
        return nextCell;
    }

    /**
     * earliest-arrival BFS from `startCell` (entered on move 1) to the food
     * a body cell with body index i can be entered on move d >= L - i 
     * returns moves needed, or -1.
     * parents are left in this.parentCell. `neighborOrder` (0-7) changes which direction is tried first, so different equally short routes can be explored.
     */
     _pathLength(env, startCell, neighborOrder = 0) {
        const { cols, rows, grid, snake, food } = env;
        const snakeLength = snake.length;
        const { visitedStamp, parentCell, bodyIndexOfCell } = this;
        const stamp = ++this.stampCounter;
        visitedStamp[startCell] = stamp; parentCell[startCell] = -1;
        if (startCell === food) return 1;
        let frontier = this.queueA, nextFrontier = this.queueB, frontierSize = 1;
        frontier[0] = startCell;
        for (let moveNumber = 1; frontierSize > 0; moveNumber++) {
            let nextSize = 0;
            for (let k = 0; k < frontierSize; k++) {
                const cell = frontier[k];
                for (let tryIndex = 0; tryIndex < 4; tryIndex++) {
                    const direction = neighborOrder < 4 ? (tryIndex + neighborOrder) & 3 : (neighborOrder - tryIndex) & 3;
                    const neighbor = neighborCell(cell, direction, cols, rows);
                    if (neighbor < 0 || visitedStamp[neighbor] === stamp) continue;
                    if (grid[neighbor] && bodyIndexOfCell[neighbor] < snakeLength - (moveNumber + 1)) continue;   // still occupied on move moveNumber+1
                    visitedStamp[neighbor] = stamp; parentCell[neighbor] = cell;
                    if (neighbor === food) return moveNumber + 1;
                    nextFrontier[nextSize++] = neighbor;
                }
            }
            const swap = frontier; frontier = nextFrontier; nextFrontier = swap; frontierSize = nextSize;
        }
        return -1;
    }

    /** after the snake follows this.path (pathLength cells, ending on the food), check if its head still reach its tail */
    _virtualSafe(env, pathLength) {
        const { cols, rows, snake } = env;
        const snakeLength = snake.length, cellCount = cols * rows;
        this.lastStrand = 0;
        if (snakeLength + 1 >= cellCount) return true;
        const { path, virtualBody, virtualBodyStamp, visitedStamp, queueA } = this;

        // virtualBody = the route (reversed, so the new head comes first) followed by as much of the old body as still fits
        let filled = 0;
        for (let i = pathLength - 1; i >= 0; i--) virtualBody[filled++] = path[i];
        for (let i = 0; filled < snakeLength + 1; i++) virtualBody[filled++] = snake[i];
        const bodyStamp = ++this.stampCounter;
        for (let i = 0; i <= snakeLength; i++) virtualBodyStamp[virtualBody[i]] = bodyStamp;
        const tail = virtualBody[snakeLength];
        virtualBodyStamp[tail] = 0;                  // the tail cell is about to be vacated, so it counts as free

        const searchStamp = ++this.stampCounter;
        let queueHead = 0, queueTail = 0, sawTail = false;
        queueA[queueTail++] = virtualBody[0]; visitedStamp[virtualBody[0]] = searchStamp;
        while (queueHead < queueTail) {
            const cell = queueA[queueHead++];
            for (let direction = 0; direction < 4; direction++) {
                const neighbor = neighborCell(cell, direction, cols, rows);
                if (neighbor < 0 || visitedStamp[neighbor] === searchStamp || virtualBodyStamp[neighbor] === bodyStamp) continue;
                if (neighbor === tail) { if (this.tidy === 0) return true; sawTail = true; }
                visitedStamp[neighbor] = searchStamp; queueA[queueTail++] = neighbor;
            }
        }
        this.lastStrand = (cellCount - snakeLength) - (queueTail - 1);   // free cells (tail counted free) the head cannot reach
        return sawTail;
    }

    /** shortest first move whose full route to the apple leaves the tail reachable. -1 if none */
    _chase(env) {
        let bestAction = -1, bestScore = Infinity;
        for (let action = 0; action < 3; action++) {
            const nextCell = this._cellAfter(env, action);
            if (nextCell < 0) continue;
            for (let neighborOrder = 0; neighborOrder < this.chaseOrders; neighborOrder++) {
                const pathLength = this._pathLength(env, nextCell, neighborOrder);
                if (pathLength < 0) break;
                if (this.tidy === 0 && pathLength >= bestScore) continue;
                let cell = env.food, pathIndex = pathLength - 1;     // rebuild the route from the parents, apple first
                while (cell !== -1) { this.path[pathIndex--] = cell; cell = this.parentCell[cell]; }
                if (!this._virtualSafe(env, pathLength)) continue;
                const score = pathLength + this.tidy * this.lastStrand;
                if (score < bestScore) { bestAction = action; bestScore = score; }
            }
        }
        return bestAction;
    }

    /** picks among tail-safe moves
     * mode 'far' is the original rule: end up farthest from the tail */
    _loiter(env, obs, repeats = 0) {
        const { cols, rows, grid, snake } = env;
        const { visitedStamp, distanceFromTail, queueA } = this;
        const tail = snake[snake.length - 1];

        // distance from the tail to every free cell, so 'far from the tail' can be scored
        const stamp = ++this.stampCounter;
        let queueHead = 0, queueTail = 0;
        queueA[queueTail++] = tail; visitedStamp[tail] = stamp; distanceFromTail[tail] = 0;
        while (queueHead < queueTail) {
            const cell = queueA[queueHead++];
            for (let direction = 0; direction < 4; direction++) {
                const neighbor = neighborCell(cell, direction, cols, rows);
                if (neighbor < 0 || visitedStamp[neighbor] === stamp || grid[neighbor]) continue;
                visitedStamp[neighbor] = stamp; distanceFromTail[neighbor] = distanceFromTail[cell] + 1; queueA[queueTail++] = neighbor;
            }
        }

        // gather candidates first: _pathLength below reuses visitedStamp/stampCounter and would corrupt the distance lookups
        const candidates = [];
        for (let action = 0; action < 3; action++) {
            const nextCell = this._cellAfter(env, action);
            if (nextCell < 0 || obs[TAIL_IDX[action]] <= 0.5) continue;
            const distance = nextCell === tail ? 0 : (visitedStamp[nextCell] === stamp ? distanceFromTail[nextCell] : -1);
            let freeNeighbors = 0;                           // free neighbours of the cell we would enter
            for (let direction = 0; direction < 4; direction++) {
                const neighbor = neighborCell(nextCell, direction, cols, rows);
                if (neighbor < 0) continue;
                if (!grid[neighbor] || (neighbor === tail && nextCell !== tail)) freeNeighbors++;
            }
            const freeCells = cols * rows - snake.length + 1;
            const strandedCells = freeCells - Math.round(obs[AREA_IDX[action]] * freeCells);
            candidates.push({ action, nextCell, distance, freeNeighbors, stepsToApple: 0, strandedCells });
        }

        if (candidates.length) {
            if (this.randLoiter && candidates.length > 1 && repeats > this.loopLimit) {
                return candidates[Math.floor(this.rng() * candidates.length)].action;   // looping: break the pattern at random
            }
            if (this.loiterMode === 'approach') {
                for (const candidate of candidates) {
                    const pathLength = this._pathLength(env, candidate.nextCell, 0);
                    candidate.stepsToApple = pathLength < 0 ? 1e9 : pathLength;
                }
            }
            const isBetter = (candidate, current) => {
                if (this.loiterMode === 'tidy' && candidate.strandedCells !== current.strandedCells) return candidate.strandedCells < current.strandedCells;
                if (this.loiterMode === 'pocket' && candidate.freeNeighbors !== current.freeNeighbors) return candidate.freeNeighbors < current.freeNeighbors;
                if (this.loiterMode === 'approach' && candidate.stepsToApple !== current.stepsToApple) return candidate.stepsToApple < current.stepsToApple;
                return candidate.distance > current.distance;
            };
            let best = candidates[0];
            for (let i = 1; i < candidates.length; i++) if (isBetter(candidates[i], best)) best = candidates[i];
            return best.action;
        }

        let bestAction = -1, bestArea = -1;                  // nothing keeps the tail reachable: roomiest move
        for (let action = 0; action < 3; action++) {
            const area = obs[AREA_IDX[action]];
            if (area > 0 && area > bestArea) { bestArea = area; bestAction = action; }
        }
        return bestAction;
    }

    /** The BFS's move: chase the apple if a tail-safe route exists, otherwise loiter */
    decide(env, obs, repeats = 0) {
        this._alloc(env.cols * env.rows);
        const snake = env.snake;
        for (let i = 0; i < snake.length; i++) this.bodyIndexOfCell[snake[i]] = i;
        const chaseAction = this._chase(env);
        this.lastMode = chaseAction >= 0 ? 'chasing' : 'loitering';
        return chaseAction >= 0 ? chaseAction : this._loiter(env, obs, repeats);
    }

    /** writes the allowed-move mask (1 = allowed) for the current state into out[0..2] */
    mask(env, obs, out) {
        this.lastMode = 'policy';
        this.steps++;
        out[0] = out[1] = out[2] = 0;

        if (env.sinceFood < this.lastSince) { this.seen.clear(); this.handedOver = false; }   // ate (or new episode) 
        this.lastSince = env.sinceFood;
        const snake = env.snake;
        const stateKey = `${snake[0]},${snake[snake.length - 1]},${snake.length},${env.food},${env.dir}`;
        const repeatCount = (this.seen.get(stateKey) || 0) + 1;
        this.seen.set(stateKey, repeatCount);

        const longEnough = snake.length >= this.bfsLenFrac * env.cols * env.rows;
        if (!this.handedOver && (obs[HUNGER_IDX] >= this.bfsHunger || repeatCount > this.loopLimit || longEnough)) this.handedOver = true;

        if (this.handedOver) {
            const bfsAction = this.decide(env, obs, repeatCount);
            if (bfsAction >= 0) { out[bfsAction] = 1; this.bfsSteps++; return out; }
            this.lastMode = 'policy';
        }
        
        let anyTailSafe = false;
        for (let action = 0; action < 3; action++) if (obs[TAIL_IDX[action]] > 0.5) { out[action] = 1; anyTailSafe = true; }
        if (anyTailSafe) {
            if (this.preferApple) {
                let someKeepApple = false;
                for (let action = 0; action < 3; action++) if (out[action] && env.appleIn[action]) someKeepApple = true;
                if (someKeepApple) for (let action = 0; action < 3; action++) if (out[action] && !env.appleIn[action]) out[action] = 0;
            }
            return out;
        }
        let largestArea = 0;                                // no tail-safe move: roomiest non-fatal
        for (let action = 0; action < 3; action++) largestArea = Math.max(largestArea, obs[AREA_IDX[action]]);
        if (largestArea > 0) { for (let action = 0; action < 3; action++) out[action] = obs[AREA_IDX[action]] === largestArea ? 1 : 0; return out; }
        out[0] = out[1] = out[2] = 1;                       // every move is fatal
        return out;
    }

    /** drop-in replacement for maskLogits: PolicyAgent(actor, (o, lg) => tailsafety.applyLogits(env, o, lg)) */
    applyLogits(env, obs, logits) {
        this.mask(env, obs, this._m);
        for (let action = 0; action < 3; action++) if (!this._m[action]) logits[action] = -1e9;
    }
}

const exp = { TailSafety };
if (typeof module !== 'undefined' && module.exports) module.exports = exp;
else globalThis.SnakeTailSafety = exp;

})();
