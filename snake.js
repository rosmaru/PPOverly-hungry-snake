/*
 * The implementation of the browser snake game. 
 * Load order (see snake.html):
 *   src/agent_weights*.js -> snake_env.js -> nn.js -> tail_safety.js -> nn_viz.js -> snake.js
 * snake_env.js / nn.js / nn_viz.js declare SnakeEnv, MLP, softmaxInto, NetworkViz as globals;
 * tail_safety.js exposes SnakeTailSafety.TailSafety.
 * 
 * Please don't sue me nokia.
 */
const canvas = document.getElementById('snakegame');
const ctx = canvas.getContext('2d');
const leftButton = document.querySelector(
    ".cellphone-top-buttons-left-top"
);
const rightButton = document.querySelector(
    ".cellphone-top-buttons-right-top"
);
const numberUnavailableAudio = new Audio("./src/nokia.mp3");
numberUnavailableAudio.volume = 0.6;
const hangUpAudio = new Audio("./src/hang_up.mp3");
const phoneDisconnectedButton = document.querySelector(
    ".cellphone-top-buttons-left-bottom"
);
const missedCallButton = document.querySelector(
    ".cellphone-top-buttons-right-bottom"
);

const UNIT_SIZE = 20;
const CANVAS_HEIGHT = 500;
const CANVAS_WIDTH = 500;
const ROWS = CANVAS_HEIGHT / UNIT_SIZE
const COLUMNS = CANVAS_WIDTH / UNIT_SIZE
const SNAKE_COLOR = "lightgreen";
const SNAKE_BORDER = "green";
const FOOD_COLOR = "red";
const TICK_INTERVAL_MS = 100;       // human speed
const HUMAN_FASTEST_TICK_MS = 40;
const AGENT_TICK_MS = 20;           // agent demo speed (lower = faster)
const AGENT_FASTEST_TICK_MS = 4;    // chrome limit is 4ms apparently
const HEAD_SIZE = UNIT_SIZE * 1.5;
const HEAD_WIDTH = UNIT_SIZE * 1.25;
const HEAD_HEIGHT = UNIT_SIZE * 1.5;
const snakeHeadImage = new Image();
snakeHeadImage.src = "src/head.png";
snakeHeadImage.onload = () => { if (state && state.status === "title") drawGame(); };

const DIRECTIONS = {
    UP: {x: 0, y: -UNIT_SIZE},
    DOWN: {x:0, y: UNIT_SIZE},
    LEFT: {x:-UNIT_SIZE, y: 0},
    RIGHT: {x:UNIT_SIZE, y:0}
};
// same clockwise order as snake_env.js (UP, RIGHT, DOWN, LEFT)
const DIR_ORDER = [DIRECTIONS.UP, DIRECTIONS.RIGHT, DIRECTIONS.DOWN, DIRECTIONS.LEFT];
const DEATH_REASON_TEXT = { wall: "Wall Collision", self: "Body Collision", starved: "Starved" };

let state;                       // the current game: snake, food, direction, status ("title" | "playing" | "gameover" | "won"), mode ("human" | "agent")
let tickInterval = null;         // setInterval handle of the running game loop
let queuedDirection = null;      // the turn requested for the next tick
let turnQueued = false;          // only one turn per tick is accepted

// ---------------------------------------------------------------------------
// Agent (PPO actor/critic) + visualization
// ---------------------------------------------------------------------------
let agentReady = false;
let actorNetwork = null;
let criticNetwork = null;
let observationBuilder = null;   // a SnakeEnv used ONLY to build observations identical to training
let actorViz = null;
let criticViz = null;
let agentSpeedSetting = 0; 
let humanSpeedSetting = 0;
const actionProbabilities = new Float32Array(3);
let safety = null;               // tail-safety safety + BFS (one per game)
let safetyOpts = {};
let lastDecision = null;         // who made the most recent move (see describeDecision)
let agentVariant = "ppo";   // key into AGENT_VARIANTS
const rawLogits = new Float32Array(3);   // PPO's own preference, before anything is removed
const maskedLogits = new Float32Array(3);   // what the safety leaves; the actor's own outputs stay untouched

// dropdown picks up the entries from here
const AGENT_VARIANTS = {
    ppo: {
        label: "PPO only",
        useMask: false,
        metrics: { runs: 100, temp: 0, mean: 479.5, median: 549, winrate: "0%" }
    },
    mask: {
        label: "PPO + tail-safety mask",
        useMask: true,
        bfs: false,                                                        // legend + wording: no BFS pathfinder
        safetyOpts: { bfsHunger: 2, loopLimit: 1e9, bfsLenFrac: 2 },       // pathfinder can never take over
        metrics: { runs: 100, temp: 0, mean: 545.9, median: 599, winrate: "0%" },
        desc: "Mask: blocks moves that could trap the snake",
    },
    bfs: {
        label: "PPO + tail-safety mask + BFS handover",
        useMask: true,
        safetyOpts: {},
        metrics: { runs: 100, temp: 0, mean: 619.5, median: 619, winrate: "37%" },
        desc: "BFS: pathfinds to the apple when hungry or looping after a certain length",
    }
};

const agentPacks = {};                       // variant key -> its own networks, hunger budget, safety options, input mask
let inputMaskIdx = [];
const actorInput = new Float32Array(43);

let enforceStarvation = true;      // "Hunger" switch
let humanSpeedup = false;          // "Speed up" switch
let humanBaseSetting = 0;          // the slider value the person chose themselves
let setHumanSpeed = null;          // moves the human slider (filled in below)
const SPEEDUP_PER_APPLE = 1;       // slider steps per apple; the slider is geometric, so each step is the same % faster

const DECISION_STYLES = {
    ppo:       { ring: null },        // PPO moved: plain white ring
    mask:      { ring: "#ffb020" },   // amber: mask blocked PPO's first choice
    chasing:   { ring: "#50f0c8" },   // teal: BFS pathfinder heading for the apple
    loitering: { ring: "#d79bfd" }    // purple: BFS pathfinder driving, no safe route yet
};
const RING_LEGEND = [
    ["PPO", "#ffffff"],
    ["mask", DECISION_STYLES.mask.ring],
    ["BFS", DECISION_STYLES.chasing.ring],
    ["BFS loitering", DECISION_STYLES.loitering.ring]
];

// scaling for side panels based on phone's on-screen height
const PANEL_TO_PHONE_HEIGHT_RATIO = 0.94;

// the network always receives its 43 inputs in the order defined in snake_env.js observe()
// these groups only decide how the input nodes are ARRANGED and LABELLED in the visualization
// rays are listed clockwise starting from the direction the snake is facing
const RAY_DIRECTION_LABELS = [
    "Front", "Front_Right", "Right", "Back_Right",
    "Back", "Back_Left", "Left", "Front_Left"
];
const INPUTS_PER_RAY = 3;   // each ray writes: wall proximity, body proximity, food-on-ray

const TITLE_GLYPHS = {
    S: ["111", "100", "111", "001", "111"],
    N: ["101", "111", "111", "111", "101"], //n on 3 columns is so cooked
    A: ["010", "101", "111", "101", "101"],
    K: ["101", "101", "110", "101", "101"],
    E: ["111", "100", "111", "100", "111"]
};
const TITLE_TEXT = "SNAKE";
const TITLE_WIDTHS = { S: 3, N: 4, A: 3, K: 3, E: 3 };
const TITLE_FIRST_COLUMN = 2.5;   // (25 - 20) / 2
const TITLE_FIRST_ROW = 6;
// staggered diagonal to uncook the n
const N_BLOCKS = [
    ...[0, 1, 2, 3, 4].flatMap(row => [[0, row], [3, row]]),
    [1, 1], [1.5, 2], [2, 3], 
];

function drawTitleBlock(x, y) {
    ctx.fillRect(x, y, UNIT_SIZE, UNIT_SIZE);
    ctx.strokeRect(x, y, UNIT_SIZE, UNIT_SIZE);
}

function drawTitle() {
    ctx.clearRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    // an apple just after the last letter
    ctx.fillStyle = FOOD_COLOR;
    ctx.fillRect(5.5 * UNIT_SIZE, (TITLE_FIRST_ROW + 0) * UNIT_SIZE, UNIT_SIZE, UNIT_SIZE);

    ctx.fillStyle = SNAKE_COLOR;
    ctx.strokeStyle = SNAKE_BORDER;
    ctx.lineWidth = 1;

    let column = TITLE_FIRST_COLUMN;
    let headPosition = null;
    [...TITLE_TEXT].forEach(letter => {
        const x0 = column * UNIT_SIZE;
        const y0 = TITLE_FIRST_ROW * UNIT_SIZE;

        if (letter === "N") {
            N_BLOCKS.forEach(([cx, cy]) => drawTitleBlock(x0 + cx * UNIT_SIZE, y0 + cy * UNIT_SIZE));
        } else {
            TITLE_GLYPHS[letter].forEach((rowPattern, rowIndex) => {
                [...rowPattern].forEach((bit, columnIndex) => {
                    if (bit !== "1") return;
                    const x = x0 + columnIndex * UNIT_SIZE, y = y0 + rowIndex * UNIT_SIZE;
                    // the head sits on the top-right cell of the S, facing right
                    if (letter === "S" && rowIndex === 0 && columnIndex === 2) {
                        headPosition = { x, y };
                        return;
                    }
                    drawTitleBlock(x, y);
                });
            });
        }
        column += TITLE_WIDTHS[letter] + 1;
    });

    if (headPosition) drawHead(headPosition, DIRECTIONS.RIGHT);

    ctx.fillStyle = "white";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "22px Courier New";
    ctx.fillText("with PPO visualisation", CANVAS_WIDTH / 2, (TITLE_FIRST_ROW + 5 + 2) * UNIT_SIZE);

    drawOverlayButtons("RUN AGENT");
}

function buildRayInputGroup(groupTitle, offsetWithinRay) {
    return {
        title: groupTitle,
        items: RAY_DIRECTION_LABELS.map((label, rayIndex) => ({
            inputIndex: rayIndex * INPUTS_PER_RAY + offsetWithinRay,
            label
        }))
    };
}

const INPUT_GROUPS = [
    buildRayInputGroup("Wall proximity", 0),
    buildRayInputGroup("Body proximity", 1),
    buildRayInputGroup("Food proximity", 2),
    {
        title: "Food direction",
        items: [
            { inputIndex: 24, label: "Ahead / Behind" },
            { inputIndex: 25, label: "Right / Left" }
        ]
    },
    {
        title: "Snake length",
        items: [{ inputIndex: 26, label: "Length" }]
    },
    {
        title: "Open area",
        items: [
            { inputIndex: 27, label: "Straight" },
            { inputIndex: 30, label: "Left" },
            { inputIndex: 33, label: "Right" }
        ]
    },
    {
        title: "Fits body",
        items: [
            { inputIndex: 28, label: "Straight" },
            { inputIndex: 31, label: "Left" },
            { inputIndex: 34, label: "Right" }
        ]
    },
    {
        title: "Tail reachable",
        items: [
            { inputIndex: 29, label: "Straight" },
            { inputIndex: 32, label: "Left" },
            { inputIndex: 35, label: "Right" }
        ]
    },
    {
        title: "Dead end",
        items: [
            { inputIndex: 36, label: "Straight" },
            { inputIndex: 37, label: "Left" },
            { inputIndex: 38, label: "Right" }
        ]
    },
    {
        title: "Hunger",
        items: [{ inputIndex: 39, label: "Steps since food" }]
    },
    {
        title: "Apple reachable",
        items: [
            { inputIndex: 40, label: "Straight" },
            { inputIndex: 41, label: "Left" },
            { inputIndex: 42, label: "Right" }
        ]
    }

];

// for keeping the two panels slightly shorter than the (scaled) phone, whatever the window size
function syncPanelHeights() {
    const phone = document.querySelector(".cellphone");
    const phoneOnScreenHeight = phone.getBoundingClientRect().height;
    const CONTROLS_RESERVED_HEIGHT = 96;
    const panelHeight = Math.min(
        phoneOnScreenHeight * PANEL_TO_PHONE_HEIGHT_RATIO,
        window.innerHeight - 16 - CONTROLS_RESERVED_HEIGHT
    );
    document.documentElement.style.setProperty("--panel-height", `${panelHeight}px`);
}

// every exported weights file, keyed by variant name (an unkeyed window.SNAKE_AGENT counts as the "all" variant)
function savedAgents() {
    const agents = { ...(window.SNAKE_AGENTS || {}) };
    if (window.SNAKE_AGENT && !agents.bfs) agents.bfs = window.SNAKE_AGENT;
    return agents;
}

function initAgent() {
    const saved = savedAgents();
    const missing = [];
    if (Object.keys(saved).length === 0) missing.push("weights (src/agent_weights_PPO_mask_bfs.js, src/agent_weights_PPO_mask.js, src/agent_weights_PPO_only.js)");
    if (typeof MLP === "undefined") missing.push("MLP (nn.js)");
    if (typeof SnakeEnv === "undefined") missing.push("SnakeEnv (snake_env.js)");
    if (typeof SnakeTailSafety === "undefined") missing.push("SnakeTailSafety (tail_safety.js)");
    if (missing.length) {
        console.warn("Agent unavailable, human mode only. Missing: " + missing.join(", "));
        return false;
    }

    for (const [key, s] of Object.entries(saved)) {
        if (!AGENT_VARIANTS[key]) { console.warn(`Ignoring weights "${key}": no such variant`); continue; }
        if (s.env && (s.env.cols !== COLUMNS || s.env.rows !== ROWS)) {
            console.warn(`"${key}" weights were trained on ${s.env.cols}x${s.env.rows} but the game is ${COLUMNS}x${ROWS}.`);
        }
        const trained = s.config || {};
        agentPacks[key] = {
            actor: MLP.fromJSON(s.actor),
            critic: MLP.fromJSON(s.critic),
            builder: new SnakeEnv({ rows: ROWS, cols: COLUMNS, ...hungerFromConfig(trained) }),
            safetyOpts: {
                bfsHunger: trained.bfsHunger ?? 0.35,
                loopLimit: trained.loopLimit ?? 2,
                preferApple: (trained.preferApple ?? 1) > 0,
                bfsLenFrac: trained.bfsLenFrac ?? 0.6
            },
            inputMaskIdx: inputMaskIndices(trained.inputMask)
        };
    }
    if (!agentPacks[agentVariant]) agentVariant = Object.keys(AGENT_VARIANTS).find(k => agentPacks[k]);
    if (!agentVariant) return false;

    const pack = agentPacks[agentVariant];
    actorViz = new NetworkViz(document.getElementById("actor-viz"), {
        mlp: pack.actor,
        title: "ACTOR  \u00b7  policy \u03c0(a | s)",
        inputGroups: INPUT_GROUPS,
        outputLabels: ACTIONS,
        outputKind: "softmax",
        ringLegend: RING_LEGEND
    });
    criticViz = new NetworkViz(document.getElementById("critic-viz"), {
        mlp: pack.critic,
        title: "CRITIC  \u00b7  value V(s)",
        inputGroups: INPUT_GROUPS,
        outputKind: "value",
        valueScale: 30
    });
    activateVariant(agentVariant);
    return true;
}

// points every "current agent" global at that variant's own weights
function activateVariant(key) {
    const pack = agentPacks[key];
    if (!pack) return;
    agentVariant = key;
    actorNetwork = pack.actor;
    criticNetwork = pack.critic;
    observationBuilder = pack.builder;
    safetyOpts = pack.safetyOpts;
    inputMaskIdx = pack.inputMaskIdx;
    actorViz.setMlp(pack.actor);
    criticViz.setMlp(pack.critic);
    const v = AGENT_VARIANTS[key];
    actorViz.ringLegend = !v.useMask ? [] : v.bfs === false ? RING_LEGEND.slice(0, 2) : RING_LEGEND;
}

// index of a game direction in clockwise order: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT (same as snake_env.js)
function directionToHeadingIndex(direction) {
    const stepX = Math.sign(direction.x);
    const stepY = Math.sign(direction.y);
    if (stepY < 0) return 0;   // UP
    if (stepX > 0) return 1;   // RIGHT
    if (stepY > 0) return 2;   // DOWN
    return 3;                  // LEFT
}

function pixelPositionToCell(position) {
    return (position.y / UNIT_SIZE) * COLUMNS + position.x / UNIT_SIZE;
}

// copy the live game state (pixels) into the observation builder (grid cells)
// so observe() sees exactly the same board the game is showing
// (grid / snake / food / dir are SnakeEnv's own field names)
function syncObservationBuilder() {
    observationBuilder.grid.fill(0);
    observationBuilder.snake = state.snake.map(pixelPositionToCell);
    for (const cell of observationBuilder.snake) {
        observationBuilder.grid[cell] = 1;
    }
    observationBuilder.food = state.food
        ? pixelPositionToCell(state.food)
        : observationBuilder.snake[0];
    observationBuilder.dir = directionToHeadingIndex(state.direction);
    observationBuilder.sinceFood = state.sinceFood;
}

function vizStatusText() {
    if (state.status === "title") return "title screen \u00b7 choose an option\n";
    const score = state.snake.length - 3;
    const whoIsPlaying = state.mode === "agent"
        ? "agent playing"
        : "human playing \u00b7 agent only observing";
    const outcome = state.status === "gameover" ? " \u00b7 game over"
        : state.status === "won" ? " \u00b7 won" : "";
    const line1 = `${whoIsPlaying} \u00b7 ${AGENT_VARIANTS[agentVariant].label} \u00b7 score ${score}${outcome}`;
    const line2 = [decisionText(), starvationText()].filter(Boolean).join(" \u00b7 ");
    return line1 + "\n" + line2;
}

function renderViz(chosenAction) {
    if (!agentReady) return;
    const d = lastDecision;
    const style = d ? DECISION_STYLES[d.source] : null;
    const onTitle = state.status === "title";
    actorViz.render({
        statusText: vizStatusText(),
        chosenAction: chosenAction === undefined ? actorViz.info.chosenAction : chosenAction,
        chosenColor: style ? style.ring : null,
        blocked: d && safety ? d.blocked : [false, false, false],
        hideNetwork: onTitle
    });
    criticViz.render({ statusText: vizStatusText(), hideNetwork: onTitle });
}

function makeTailSafety() {
    const variant = AGENT_VARIANTS[agentVariant];
    return agentReady && variant.useMask
        ? new SnakeTailSafety.TailSafety({ ...safetyOpts, ...variant.safetyOpts })
        : null;
}

function argmax(values) {
    let best = 0;
    for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
    return best;
}

function describeDecision(ppoChoice, finalChoice, openMoves) {
    const mode = safety ? safety.lastMode : "policy";
    const source = mode === "chasing" || mode === "loitering" ? mode
        : finalChoice !== ppoChoice ? "mask" : "ppo";
    return { source, ppoChoice, finalChoice, openMoves };
}

function decisionText() {
    const d = lastDecision;
    if (!d) return "";
    if (state.mode !== "agent") return `agent would play ${ACTIONS[d.finalChoice]}`;
    const agreement = d.finalChoice !== d.ppoChoice
        ? ` \u00b7 overrules PPO (wanted ${ACTIONS[d.ppoChoice]})` : " \u00b7 PPO agrees";
    switch (d.source) {
        case "mask":      return `tail-safety mask blocked PPO (wanted ${ACTIONS[d.ppoChoice]})`;
        case "chasing":   return "BFS chasing apple" + agreement;
        case "loitering": return "BFS loitering, no safe route to apple" + agreement;
        default:          return safety ? `PPO chose \u00b7 ${d.openMoves} of 3 moves open` : "PPO chose";
    }
}

function starvationLimit() {
    return observationBuilder
        ? observationBuilder.starvationLimit(state.snake.length)
        : 100 + 5 * state.snake.length;
}

function checkStarvation() {
    if (!enforceStarvation || !state || state.status !== "playing") return false;
    if (state.sinceFood <= starvationLimit()) return false;
    state.status = "gameover";
    state.endReason = "starved";
    return true;
}

function starvationText() {
    const movesLeft = starvationLimit() - state.sinceFood;
    if (movesLeft > 0) return `starves in ${movesLeft.toLocaleString()} moves`;
    return enforceStarvation ? "starved" : "starving (not enforced)";
}


// runs both networks on the current board (also while a human plays, purely for display)
// returns the greedy action: 0 = straight, 1 = turn left, 2 = turn right
function agentThink(force = false) {
    if (!agentReady || (state.status !== "playing" && !force)) return 0;

    syncObservationBuilder();
    const observation = observationBuilder.observe();
    const logits = actorNetwork.forward(maskedCopy(observation, inputMaskIdx, actorInput));
    rawLogits.set(logits);
    const ppoChoice = argmax(rawLogits);

    maskedLogits.set(rawLogits);
    if (safety) safety.applyLogits(observationBuilder, observation, maskedLogits);   // blocked moves become -1e9
    let openMoves = 0;
    for (let i = 0; i < 3; i++) if (maskedLogits[i] > -1e8) openMoves++;
    softmaxInto(maskedLogits, actionProbabilities);
    const bestAction = argmax(actionProbabilities);
    lastDecision = describeDecision(ppoChoice, bestAction, openMoves);
    lastDecision.blocked = [0, 1, 2].map(i => maskedLogits[i] <= -1e8);

    criticNetwork.forward(observation);
    renderViz(bestAction);
    return bestAction;
}

// runs the active agent on the board currently in state (also after game over) so the panels
// show real inputs and activations instead of an untouched network
function showCurrentBoard() {
    if (!agentReady || !state) return;
    if (state.status === "title") { renderViz(); return; }   // title screen hides the networks anyway
    agentThink(true);
    if (safety) safety.reset();      // the next tick re-reads this board; don't count it twice
}

// turns the agent's relative action (straight / left / right) into a queued absolute direction.
function applyAgentAction(action) {
    const currentHeading = directionToHeadingIndex(state.direction);
    const newHeading = action === 1 ? (currentHeading + 3) & 3
        : action === 2 ? (currentHeading + 1) & 3
        : currentHeading;
    requestDirection(DIR_ORDER[newHeading], true);
}

// ---------------------------------------------------------------------------
// Game
// ---------------------------------------------------------------------------
function createGameState(mode) {
    const snake = [
        { x: 2 * UNIT_SIZE, y: 0 },
        { x: 1 * UNIT_SIZE, y: 0 },
        { x: 0, y: 0 }
    ];

    const food = createFood(snake);

    return {
        snake,
        food,
        direction: DIRECTIONS.RIGHT,
        status: food ? "playing" : "won",
        mode,                 // "human" | "agent"
        sinceFood: 0,         // ticks since last food (agent demo only: same hunger rule as training)
        endReason: null
    };
}

function updateGame() {
    if (state.status !== "playing") {
        return;
    }

    if (checkStarvation()) return;   // checked before every move, so flipping the switch on takes effect at once

    const direction = queuedDirection || state.direction;

    // reset input queue for the next tick.
    queuedDirection = null;
    turnQueued = false;

    const head = {
        x: state.snake[0].x + direction.x,
        y: state.snake[0].y + direction.y
    };

    const ateFood =
        head.x === state.food.x &&
        head.y === state.food.y;

    // check wall collision
    if (hitWall(head)) {
        state.status = "gameover";
        state.endReason = "wall";
        return;
    }

    // when not eating, the tail moves away
    // therefore, entering the current tail position is allowed
    const bodyToCheck = ateFood
        ? state.snake
        : state.snake.slice(0, -1);

    if (hitsBody(head, bodyToCheck)) {
        state.status = "gameover";
        state.endReason = "self";
        return;
    }

    // calculate the new snake position
    const newSnake = [
        head,
        ...state.snake.slice(
            0,
            state.snake.length - (ateFood ? 0 : 1)
        )
    ];

    // commit the new state only after collision checks
    state.snake = newSnake;
    state.direction = direction;

    // generate new food if necessary
    if (ateFood) {
        state.sinceFood = 0;
        if (state.mode === "human" && humanSpeedup) {
            setHumanSpeed(Math.min(100, humanSpeedSetting + SPEEDUP_PER_APPLE));
        }
        state.food = createFood(newSnake);

        if (!state.food) {
            state.status = "won";
        }
    } else {
        state.sinceFood++;
        checkStarvation();
    }
}

function sameDirection(firstDirection, secondDirection) {
    return firstDirection.x === secondDirection.x && firstDirection.y === secondDirection.y;
}

function oppositeDirection(firstDirection, secondDirection) {
    return firstDirection.x === -secondDirection.x && firstDirection.y === -secondDirection.y;
}

function hitWall(head) {
    return (
        head.x < 0 ||
        head.x >= CANVAS_WIDTH ||
        head.y < 0 ||
        head.y >= CANVAS_HEIGHT
    );
}

function hitsBody(head, body) {
    return body.some(
        part =>
            part.x === head.x &&
            part.y === head.y
    );
}

function createFood(snake) {
    const occupied = new Set(
        snake.map(part => `${part.x},${part.y}`)
    );

    const freeCells = [];

    for (let y = 0; y < ROWS; y++) {
        for (let x = 0; x < COLUMNS; x++) {
            const px = x * UNIT_SIZE;
            const py = y * UNIT_SIZE;

            if (!occupied.has(`${px},${py}`)) {
                freeCells.push({ x: px, y: py });
            }
        }
    }

    if (freeCells.length === 0) {
        return null;
    }

    const randomIndex = Math.floor(
        Math.random() * freeCells.length
    );

    return freeCells[randomIndex];
}

function gameLoop() {
    // 1) The networks look at the board (visualization refreshes here)
    const action = agentThink();

    // 2) In demo mode the agent's decision becomes the queued turn
    if (state.mode === "agent") {
        applyAgentAction(action);
    }

    // 3) Advance the game as usual.
    updateGame();
    drawGame();

    if (state.status !== "playing") {
        clearInterval(tickInterval);
        tickInterval = null;
        renderViz();   // refresh the status line (game over / won)
    }
}

function showTitle() {
    document.body.classList.add("title-screen");
    if (tickInterval !== null) { clearInterval(tickInterval); tickInterval = null; }
    state = createGameState("human");
    state.status = "title";
    safety = makeTailSafety();
    lastDecision = null;
    drawGame();
    renderViz();
}

function startGame(mode = "human") {
    // prevent multiple game loops
    document.body.classList.remove("title-screen")
    if (tickInterval !== null) {
        clearInterval(tickInterval);
        tickInterval = null;
    }
    if (humanSpeedup && setHumanSpeed) setHumanSpeed(humanBaseSetting);   // every retry starts from the saved speed

    state = createGameState(mode);
    safety = makeTailSafety();

    queuedDirection = null;
    turnQueued = false;

    agentThink();                 // show the networks on the opening board
    if (safety) safety.reset();   // the first tick re-reads this board; don't count it twice
    lastDecision = null;          // no move has been made yet, so no border
    renderViz();
    drawGame();

    tickInterval = setInterval(gameLoop, currentTickMs(mode));
}


// body segments only: index 0 is the head, which drawHead() paints separately
function drawSnake(body) {
    ctx.fillStyle = SNAKE_COLOR;
    ctx.strokeStyle = SNAKE_BORDER;
    ctx.lineWidth = 1;

    for (let i = 1; i < body.length; i++) {
        const part = body[i];

        ctx.fillRect(
            part.x,
            part.y,
            UNIT_SIZE,
            UNIT_SIZE
        );

        ctx.strokeRect(
            part.x,
            part.y,
            UNIT_SIZE,
            UNIT_SIZE
        );
    }
}

function drawHead(head, direction) {
    ctx.save();

    // move origin to centre of head
    ctx.translate(
        head.x + UNIT_SIZE / 2,
        head.y + UNIT_SIZE / 2
    );

    // orientation offsets
    let angle = Math.PI / 2;

    if (direction === DIRECTIONS.DOWN) angle = Math.PI;
    if (direction === DIRECTIONS.LEFT) angle = -Math.PI / 2;
    if (direction === DIRECTIONS.UP) angle = 0;

    ctx.rotate(angle);

    // draw ellipse elongated horizontally in local coordinates
    ctx.beginPath();
    ctx.ellipse(
        0,
        0,
        HEAD_WIDTH / 2,
        HEAD_HEIGHT / 2,
        0,
        0,
        Math.PI * 2
    );

    ctx.fillStyle = SNAKE_COLOR;
    ctx.fill();

    ctx.strokeStyle = SNAKE_BORDER;
    ctx.stroke();

    // draw eyes and tongue image (badly drawn)
    ctx.drawImage(
        snakeHeadImage,
        -HEAD_SIZE / 2,
        -HEAD_SIZE / 2,
        HEAD_SIZE,
        HEAD_SIZE
    );

    ctx.restore();
}

function drawFood(food) {
    if (!food) return;

    ctx.fillStyle = FOOD_COLOR;

    ctx.fillRect(
        food.x,
        food.y,
        UNIT_SIZE,
        UNIT_SIZE
    );
}

// clickable areas of the two game-over options, measured every time the overlay is drawn so they always match the label text. 
// each is { left, right, top, bottom } in canvas pixels (or null)
const OVERLAY_BUTTON_TOP = 420;
const OVERLAY_BUTTON_PADDING = 10;
const OVERLAY_LABEL_MARGIN = 10;
let overlayButtons = { human: null, agent: null };

function drawOverlay(message, subtitle = null) {
    ctx.fillStyle = "rgba(0, 0, 0, 0.75)";
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "white";
    ctx.font = "bold 40px Arial";
    ctx.fillText(message, CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2 - 38);

    let scoreY = CANVAS_HEIGHT / 2 + 15;
    if (subtitle) {                                   // reason for the game over
        ctx.font = "22px Arial";
        ctx.fillStyle = "rgba(255, 255, 255, 0.8)";
        ctx.fillText(subtitle, CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2 + 2);
        ctx.fillStyle = "white";
        scoreY = CANVAS_HEIGHT / 2 + 54;              // blank line between the reason and the score
    }

    ctx.font = "20px Arial";
    ctx.fillText(`Score: ${state.snake.length - 3}`, CANVAS_WIDTH / 2, scoreY);
    drawOverlayButtons("RUN AGENT")
}

function drawOverlayButtons(agentLabel) {
    ctx.font = "bold 20px Arial";
    ctx.fillStyle = "white";
    ctx.textBaseline = "bottom";
    const labelBaselineY = CANVAS_HEIGHT - 5;
    overlayButtons = { human: null, agent: null };

    const humanLabel = "TRY AS HUMAN";
    ctx.textAlign = "left";
    ctx.fillText(humanLabel, OVERLAY_LABEL_MARGIN, labelBaselineY);
    overlayButtons.human = {
        left: 0,
        right: OVERLAY_LABEL_MARGIN + ctx.measureText(humanLabel).width + OVERLAY_BUTTON_PADDING,
        top: OVERLAY_BUTTON_TOP,
        bottom: CANVAS_HEIGHT
    };

    if (agentReady) {
        ctx.textAlign = "right";
        ctx.fillText(agentLabel, CANVAS_WIDTH - OVERLAY_LABEL_MARGIN, labelBaselineY);
        overlayButtons.agent = {
            left: CANVAS_WIDTH - OVERLAY_LABEL_MARGIN - ctx.measureText(agentLabel).width - OVERLAY_BUTTON_PADDING,
            right: CANVAS_WIDTH,
            top: OVERLAY_BUTTON_TOP,
            bottom: CANVAS_HEIGHT
        };
    }
}

function isInsideButton(button, pointX, pointY) {
    return Boolean(button) &&
        pointX >= button.left && pointX <= button.right &&
        pointY >= button.top && pointY <= button.bottom;
}

function handleCanvasClick(event) {
    if (state.status !== "gameover" && state.status !== "won" && state.status !== "title") {
        return;
    }

    const rect = canvas.getBoundingClientRect();

    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    const mouseX = (event.clientX - rect.left) * scaleX;
    const mouseY = (event.clientY - rect.top) * scaleY;

    if (isInsideButton(overlayButtons.human, mouseX, mouseY)) {
        startGame("human");
        return;
    }

    if (isInsideButton(overlayButtons.agent, mouseX, mouseY)) {
        startGame("agent");
    }
}

function drawGame() {
    if (state.status === "title") { drawTitle(); return; }
    ctx.clearRect(
        0, 0,
        CANVAS_WIDTH,
        CANVAS_HEIGHT
    );

    drawSnake(state.snake);
    drawHead(state.snake[0],state.direction)
    drawFood(state.food);

    if (state.status === "gameover") {
        drawOverlay("GAME OVER", DEATH_REASON_TEXT[state.endReason]);
    }

    if (state.status === "won") {
        drawOverlay("YOU WIN!");
    }
}

// fromAgent = true only for the agent's own decisions
// human input is ignored during the demo
function requestDirection(requestedDirection, fromAgent = false) {
    if (!requestedDirection || state.status !== "playing") {
        return;
    }

    if (state.mode === "agent" && !fromAgent) {
        return;
    }

    // only allow one direction change per tick.
    if (turnQueued) {
        return;
    }

    // prevent reversing direction
    if (oppositeDirection(state.direction, requestedDirection)) {
        return;
    }

    if (sameDirection(state.direction, requestedDirection)) {
        return;
    }

    queuedDirection = requestedDirection;
    turnQueued = true;
}

function handleInput(event) {
    if (event.target.closest && event.target.closest(".nn-control")) return;
    const keyDirections = {
        ArrowUp: DIRECTIONS.UP,
        ArrowDown: DIRECTIONS.DOWN,
        ArrowLeft: DIRECTIONS.LEFT,
        ArrowRight: DIRECTIONS.RIGHT,

        w: DIRECTIONS.UP,
        s: DIRECTIONS.DOWN,
        a: DIRECTIONS.LEFT,
        d: DIRECTIONS.RIGHT
    };

    const requestedDirection = keyDirections[event.key];

    if (!requestedDirection) {
        return;
    }

    event.preventDefault();
    requestDirection(requestedDirection);
}


function handleButtonInput(event) {
    const button = event.target.closest("[data-direction]");

    if (!button) {
        return;
    }

    const buttonDirections = {
        UP: DIRECTIONS.UP,
        DOWN: DIRECTIONS.DOWN,
        LEFT: DIRECTIONS.LEFT,
        RIGHT: DIRECTIONS.RIGHT
    };

    const requestedDirection =
        buttonDirections[button.dataset.direction];

    requestDirection(requestedDirection);
}

function bindVariantSelect() {
    const trigger = document.getElementById("agent-variant");
    const menu = document.getElementById("agent-dropdown");
    const list = document.getElementById("agent-list");
    if (!trigger || !menu || !list) return;

    // 479.5 -> "479.5", 549 -> "549"; strings like "37%" pass through; missing -> dash
    const fmt = v => v === undefined || v === null || v === "" ? "\u2013"
        : typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(1)) : String(v);
    const cell = text => { const s = document.createElement("span"); s.textContent = text; return s; };

    // "@avg 100 seeds" / "1 run each" = how the numbers were produced (bench.js --episodes=100 --temps=0)
    const evalText = m => m.runs === undefined && m.temp === undefined ? "\u2013": `avg @${m.runs ?? "?"} seeds\n1 run each`;
    const rows = {};
    list.textContent = "";
    for (const [key, variant] of Object.entries(AGENT_VARIANTS)) {
        const m = variant.metrics || {};
        const available = Boolean(agentPacks[key]);
        const row = document.createElement("div");
        row.className = "agent-option" + (available ? "" : " disabled");
        row.setAttribute("role", "option");
        row.setAttribute("aria-disabled", String(!available));
        row.tabIndex = available ? 0 : -1;
        row.title = available ? "" : "No weights file loaded";
        const nameCell = cell(variant.label + (available ? "" : " (no weights)"));
        if (variant.desc) {
            const note = document.createElement("small");   // not a span, so the column styles don't apply to it
            note.textContent = variant.desc;
            nameCell.appendChild(note);
        }
        row.append(nameCell, cell(fmt(m.mean)), cell(fmt(m.median)), cell(fmt(m.winrate)), cell(evalText(m)));
        if (available) row.addEventListener("click", () => choose(key));
        rows[key] = row;
        list.appendChild(row);
    }

    function refresh() {
        const current = AGENT_VARIANTS[agentVariant];
        trigger.textContent = current ? current.label : "No agent";
        trigger.title = trigger.textContent;
        for (const [key, row] of Object.entries(rows)) {
            row.classList.toggle("selected", key === agentVariant);
            row.setAttribute("aria-selected", String(key === agentVariant));
        }
    }

    function setOpen(open) {
        menu.classList.toggle("hidden", !open);
        trigger.setAttribute("aria-expanded", String(open));
        if (open) {
            const target = rows[agentVariant] && !rows[agentVariant].classList.contains("disabled")
                ? rows[agentVariant] : list.querySelector(".agent-option:not(.disabled)");
            if (target) target.focus();
        }
    }

    function choose(key) {
        setOpen(false);
        if (key !== agentVariant) {
            activateVariant(key);
            lastDecision = null;
            safety = makeTailSafety();
            showCurrentBoard();   // new agent reads this board; a running game carries on
        }
        refresh();
        trigger.blur();                          // hand the arrow keys back to the game
    }

    trigger.addEventListener("click", () => setOpen(menu.classList.contains("hidden")));
    trigger.addEventListener("keydown", e => {
        if (e.key === "ArrowDown") { e.preventDefault(); setOpen(true); }
    });
    menu.addEventListener("keydown", e => {
        const items = [...list.querySelectorAll(".agent-option:not(.disabled)")];
        const i = items.indexOf(document.activeElement);
        if (e.key === "ArrowDown" && items.length) { e.preventDefault(); items[(i + 1) % items.length].focus(); }
        else if (e.key === "ArrowUp" && items.length) { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
        else if ((e.key === "Enter" || e.key === " ") && i >= 0) { e.preventDefault(); items[i].click(); }
        else if (e.key === "Escape") { setOpen(false); trigger.focus(); }
    });
    document.addEventListener("click", e => {
        if (!e.target.closest("#agent-selector")) setOpen(false);
    });

    refresh();
}

function playNumberUnavailable() {
    // only start playback if it isn't already playing
    if (!numberUnavailableAudio.paused) return;

    numberUnavailableAudio.currentTime = 0;
    numberUnavailableAudio.play();
}

function playHangUp() {
    // stop nokia tune if it is currently playing
    numberUnavailableAudio.pause();
    numberUnavailableAudio.currentTime = 0;

    // play the hang-up sound
    hangUpAudio.currentTime = 0;
    hangUpAudio.play();
}

syncPanelHeights();
window.addEventListener("resize", syncPanelHeights);
bindSpeedSlider("agent-speed", "agent-speed-readout", "agent", value => { agentSpeedSetting = value; });
setHumanSpeed = bindSpeedSlider("player-speed", "player-speed-readout", "human", value => { humanSpeedSetting = value; });
humanBaseSetting = humanSpeedSetting;
// typing or dragging sets the new base. code changes don't fire the input, so the creeping speed never overwrites it
document.getElementById("player-speed").addEventListener("input", e => { humanBaseSetting = Number(e.target.value); });
bindToggles();
agentReady = initAgent();
bindVariantSelect();

showTitle();
window.addEventListener("keydown", handleInput);

// physical phone buttons
document.querySelector(".cellphone")
    .addEventListener("click", handleButtonInput);

canvas.addEventListener("click", handleCanvasClick);

// Left button = play as a human 
// works on the game over / win screen and also mid-demo (so don't have to wait for the agent to finish)
leftButton.addEventListener("click", function(event) {
    if (state.mode === "agent" || state.status === "gameover" || state.status === "won" || state.status === "title") {
        event.stopPropagation();
        startGame("human");
    }
});

// Right button = (re)run the agent demo from the game over / win screen, or restart it mid-demo
rightButton.addEventListener("click", function(event) {
    if (!agentReady) return;
    if (state.mode === "agent" || state.status === "gameover" || state.status === "won" || state.status === "title") {
        event.stopPropagation();
        startGame("agent");
    }
});

// each slider step changes the speed by the same percentage (geometric blend of slowest -> fastest)
function intervalForSetting(setting, slowestMs, fastestMs) {
    return Math.round(slowestMs * Math.pow(fastestMs / slowestMs, setting / 100));
}

function currentTickMs(mode) {
    return mode === "agent"
        ? intervalForSetting(agentSpeedSetting, AGENT_TICK_MS, AGENT_FASTEST_TICK_MS)
        : intervalForSetting(humanSpeedSetting, TICK_INTERVAL_MS, HUMAN_FASTEST_TICK_MS);
}

// applies a new speed immediately if a game of that kind is running
function restartTickTimer() {
    if (tickInterval === null || !state || state.status !== "playing") return;
    clearInterval(tickInterval);
    tickInterval = setInterval(gameLoop, currentTickMs(state.mode));
}

function bindSpeedSlider(sliderId, readoutId, mode, storeSetting) {
    const slider = document.getElementById(sliderId);
    const readout = document.getElementById(readoutId);
    if (!slider || !readout) return;

    const apply = () => {
        storeSetting(Number(slider.value));
        readout.textContent = `${currentTickMs(mode)} ms`;
        if (state && state.mode === mode) restartTickTimer();
    };
    slider.addEventListener("input", apply);
    // after using the mouse, hand the arrow keys back to the snake
    slider.addEventListener("pointerup", () => slider.blur());
    apply();   // also picks up a value the browser restored on reload
    return value => { slider.value = value; apply(); };   // moves the slider by code, and updates readout and timer
}

function bindToggles() {
    const hunger = document.getElementById("enforce-hunger");
    const speedup = document.getElementById("human-speedup");
    if (hunger) {
        enforceStarvation = hunger.checked;
        hunger.addEventListener("change", () => {
            enforceStarvation = hunger.checked;
            hunger.blur();                  // hand the keys back to the game
            if (state) renderViz();         // refresh the countdown text
        });
    }
    if (speedup) {
        humanSpeedup = speedup.checked;
        speedup.addEventListener("change", () => {
            humanSpeedup = speedup.checked;
            speedup.blur();
            if (humanSpeedup) humanBaseSetting = humanSpeedSetting;   // remember where it was when switched ON
            // switching OFF: do nothing, the slider stays where it is and the saved value is kept
        });
    }
}


phoneDisconnectedButton.addEventListener("click", playNumberUnavailable);
missedCallButton.addEventListener("click", playHangUp);
