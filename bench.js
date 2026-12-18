'use strict';
/**
 * bench.js - benchmark exported Snake agents on identical seeds in parallel.
 *
 * Loads the .js files written by export_weights.js (window.SNAKE_AGENT / window.SNAKE_AGENTS.<key>)
 * and also raw .json files. Models may be PPO-only or PPO + mask (+ BFS).
 *
 * Model spec:   [label=]file[#key][@mode]
 *   file   weights .js (or .json). A .js with several keys and no #key expands to all of them.
 *   #key   pick one key from window.SNAKE_AGENTS
 *   @mode  ppo | tiers | tailsafe | maskonly   (default: from the saved config.safety; none -> ppo)
 *          maskonly = tail-safety mask with the BFS pathfinder forced off.
 *          The mode column reads: ppo | tiers | mask (pathfinder off) | mask+bfs (can take over).
 *          Use it to run the same weights with and without the mask, e.g. combo.js@ppo 
 *
 * Examples:
 *   node bench.js --model=ppo=src/ppo_weights.js --model=combo=src/agent_weights_PPO_mask_bfs.js
 *   node bench.js --model=src/ppo_weights.js@ppo --model=src/ppo_weights.js@mask --episodes=200 --temps=0,0.5,1
 *
 * Options (all --name=value):
 *   episodes=200   per model per temperature
 *   temps=0        comma list; 0 = greedy argmax, >0 = sample from softmax(logits / T)
 *   seed=1000000   first env seed (episode e uses seed+e; identical for every model)
 *   jobs=<cpus-1>  worker threads
 *   grid=25 hungerBase=100 hungerPerSegment=4    env rules shared by ALL models (fair comparison)
 *   tailsafety=./tailsafety   module exporting { TailSafety } (only loaded if a model runs in masked mode)
 *   safetyFromConfig=1  also pass bfsLenFrac/chaseOrders/randLoiter/loiterMode/tidy/seed from each model's saved config
 *                     (train.js never passes these to TailSafety, so default is off)
 *   envFromModel=1  run each model on ITS OWN saved grid / hungerBase / hungerPerSegment instead of the shared rules
 *   safetyOpts='{"tidy":0.5,"loiterMode":"tidy"}'   extra TailSafety options, JSON, merged over the ones
 *                     taken from each model's config (bfsHunger, loopLimit, preferApple), applies to all masked runs
 *   low=100 late=500 near=<0.96*(cells-3)>        score bands for the tables
 *   worst=3        list the N lowest-scoring episodes (with seeds) per row
 *   json=out.json  dump every episode result
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const os = require('os');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');
const { SnakeEnv, OBS_DIM, mulberry32, maskLogits, inputMaskIndices, maskedCopy } = require('./snake_env');
const { MLP, softmaxInto, sampleCategorical } = require('./nn');

/** determine if model's logits tail-safety masked.*/
function makeSafety(model, env, safetyModule) {
    if (model.mode === 'tailsafe') {
        const tailSafety = new safetyModule.TailSafety(model.safetyOpts);
        return { filterLogits: (obs, logits) => tailSafety.applyLogits(env, obs, logits), tailSafety };
    }
    if (model.mode === 'tiers') return { filterLogits: maskLogits };
    return { filterLogits: null };                                    // pure PPO
}

// ======================================================================= worker
// each worker loads every model once, then plays whichever episode the main thread sends next
function workerMain() {
    const { models, temps, cfg } = workerData;
    const safetyModule = models.some(model => model.mode === 'tailsafe') ? require(path.resolve(cfg.tailSafety)) : null;
    const prepared = models.map(model => {
        const sizes = model.payload.actor.sizes;
        return {
            actor: MLP.fromJSON(model.payload.actor),
            maskedInputIndices: inputMaskIndices(model.inputMask),
            actorInput: new Float32Array(OBS_DIM),
            probabilities: new Float32Array(sizes[sizes.length - 1]),
        };
    });

    /** plays one episode of task = { mi: model index, ti: temperature index, ep: episode number }. */
    function playEpisode(task) {
        const model = models[task.mi], agent = prepared[task.mi], temperature = temps[task.ti];
        const seed = cfg.seed + task.ep;
        const ownEnvRules = cfg.envFromModel ? model.env : {};
        const grid = ownEnvRules.grid || cfg.grid;
        const env = new SnakeEnv({ rows: grid, cols: grid, seed,
                                   hungerBase: ownEnvRules.hungerBase ?? cfg.hungerBase,
                                   hungerPerSegment: ownEnvRules.hungerPerSegment ?? cfg.hungerPerSegment });
        const rng = mulberry32(Math.imul(seed, 2654435761) >>> 0);   // sampling stream: same for every model
        const safety = makeSafety(model, env, safetyModule);
        let obs = env.reset();
        for (;;) {
            const logits = agent.actor.forward(maskedCopy(obs, agent.maskedInputIndices, agent.actorInput));
            if (safety.filterLogits) safety.filterLogits(obs, logits);   // safety sees the full observation
            let action = 0;
            if (temperature > 0) {
                for (let i = 0; i < logits.length; i++) logits[i] /= temperature;
                softmaxInto(logits, agent.probabilities);
                action = sampleCategorical(agent.probabilities, rng);
            } else {
                softmaxInto(logits, agent.probabilities);
                for (let i = 1; i < agent.probabilities.length; i++) if (agent.probabilities[i] > agent.probabilities[action]) action = i;
            }
            const result = env.step(action);
            if (result.done) {
                const ts = safety.tailSafety;
                return { mi: task.mi, ti: task.ti, ep: task.ep, seed, score: result.info.score, steps: result.info.steps, reason: result.info.reason,
                         bfs: ts && ts.steps ? ts.bfsSteps / ts.steps : null };   // share of moves chosen by the bfs
            }
            obs = result.obs;
        }
    }

    parentPort.on('message', task => {
        if (task === null) { parentPort.close(); return; }
        parentPort.postMessage({ type: 'result', result: playEpisode(task) });
    });
    parentPort.postMessage({ type: 'ready' });
}

// ======================================================================= main
function die(message) { console.error(message); process.exit(1); }

function parseArgs(argv) {
    const cfg = { model: [], episodes: 200, temps: [0], seed: 1000000, jobs: Math.max(1, os.cpus().length - 1),
                  grid: 25, hungerBase: 100, hungerPerSegment: 4, tailSafety: './tail_safety', safetyOpts: '', safetyFromConfig: 0, envFromModel: 0,
                  low: 100, late: 500, near: null, worst: 3, json: '' };
    for (const arg of argv) {
        const match = /^--(\w+)=(.*)$/.exec(arg);
        if (!match || !(match[1] in cfg)) die('Unknown/invalid arg: ' + arg);
        const [, name, value] = match;
        if (name === 'model') cfg.model.push(value);
        else if (name === 'temps') cfg.temps = value.split(',').map(Number);
        else if (typeof cfg[name] === 'number' || cfg[name] === null) cfg[name] = Number(value);
        else cfg[name] = value;
    }
    if (cfg.temps.some(temperature => !(temperature >= 0))) die('--temps must be non-negative numbers');
    if (cfg.near === null) cfg.near = Math.floor(0.96 * (cfg.grid * cfg.grid - 3));
    return cfg;
}

/** read a weights .js (evaluated in a sandbox with a fake window) or .json -> { key: payload }. */
function readAgents(file) {
    const text = fs.readFileSync(file, 'utf8');
    if (/\.json$/i.test(file)) return { '': JSON.parse(text) };
    const sandbox = { window: {} };
    vm.runInNewContext(text, sandbox);
    const sandboxWindow = sandbox.window, agents = {};
    if (sandboxWindow.SNAKE_AGENT) agents[''] = sandboxWindow.SNAKE_AGENT;
    Object.assign(agents, sandboxWindow.SNAKE_AGENTS || {});
    return JSON.parse(JSON.stringify(agents));                       // detach from the sandbox realm
}

const BFS_OFF = { bfsHunger: 2, loopLimit: 1e9, bfsLenFrac: 2 };   // BFS can never latch (dont use infinity since JSON turns infinity into null)
const SAFETY_KEYS = ['bfsLenFrac', 'chaseOrders', 'randLoiter', 'loiterMode', 'tidy', 'seed'];
const pick = (object, keys) => Object.fromEntries(keys.filter(key => object[key] !== undefined).map(key => [key, object[key]]));

/** turns --model specs into the list of models to benchmark (one spec can expand to several models). */
function resolveModels(specs, extraSafety = {}, safetyFromConfig = false) {
    const models = [];
    for (const spec of specs) {
        const specMatch = /^(?:([^=]+)=)?([^#@]+)(?:#(\w+))?(?:@(ppo|tiers|tailsafe|maskonly))?$/.exec(spec);
        if (!specMatch) die('Bad --model spec: ' + spec);
        const [, label, file, key, requestedMode] = specMatch;
        let agents;
        try { agents = readAgents(file); } catch (error) { die(`Cannot read ${file}: ${error.message}`); }
        const keys = key !== undefined ? [key] : Object.keys(agents);
        if (!keys.length) die(`No agents found in ${file}`);
        for (const agentKey of keys) {
            const agent = agents[agentKey];
            if (!agent) die(`No agent "${agentKey}" in ${file} (has: ${Object.keys(agents).join(', ') || 'none'})`);
            const name = label ? (keys.length > 1 ? `${label}:${agentKey}` : label)
                               : (agentKey || path.basename(file, path.extname(file)));
            if (agent.obsDim !== OBS_DIM || !agent.actor || agent.actor.sizes[0] !== OBS_DIM) {
                console.warn(`SKIP ${name}: obsDim ${agent.obsDim} / input ${agent.actor && agent.actor.sizes[0]} != OBS_DIM ${OBS_DIM}`);
                continue;
            }
            const config = agent.config || {};
            const modeFromConfig = { tailsafe: 'tailsafe', shield: 'tailsafe', tiers: 'tiers', mask: 'tiers', none: 'ppo' }[config.safety];
            if (!requestedMode && !modeFromConfig)
                console.warn(`WARN ${name}: config.safety is ${config.safety === undefined ? 'missing' : JSON.stringify(config.safety)}, defaulting to PPO-only. ` +
                             `If this is a masked/controller model, add @tailsafe to the spec.`);
            let mode = requestedMode || modeFromConfig || 'ppo';
            const safetyOpts = { bfsHunger: config.bfsHunger ?? 0.35, loopLimit: config.loopLimit ?? 2, preferApple: (config.preferApple ?? 1) > 0,
                                 bfsLenFrac: config.bfsLenFrac ?? 0.6,          // snake.js reads it from the saved config too
                                 ...(safetyFromConfig ? pick(config, SAFETY_KEYS) : {}) };
            if (mode === 'maskonly') { mode = 'tailsafe'; Object.assign(safetyOpts, BFS_OFF); }
            Object.assign(safetyOpts, extraSafety);
            const bfsOff = safetyOpts.bfsHunger >= 1 && safetyOpts.loopLimit >= 1e6 && safetyOpts.bfsLenFrac >= 1;
            models.push({
                label: name,
                mode,
                tag: mode === 'tailsafe' ? (bfsOff ? 'mask' : 'mask+bfs') : mode,
                inputMask: config.inputMask || '',
                safetyOpts,
                env: { grid: agent.env && agent.env.rows, hungerBase: config.hungerBase, hungerPerSegment: config.hungerPerSegment },
                storedEval: agent.eval ? { mean: agent.eval.meanScore, n: agent.eval.episodes } : null,
                trainedUpdates: agent.trainedUpdates,
                payload: { actor: agent.actor },
            });
        }
    }
    return models;
}

/** summary numbers for one row of the report (one model at one temperature). */
function stats(results, cfg) {
    const scores = results.map(result => result.score).sort((a, b) => a - b), count = scores.length;
    const quantile = fraction => scores[Math.min(count - 1, Math.floor(count * fraction))];
    const scoreBand = result => result.score < cfg.low ? 'low' : result.score >= cfg.late ? 'late' : 'mid';
    const deaths = { low: {}, mid: {}, late: {} };
    for (const result of results) { const band = deaths[scoreBand(result)]; band[result.reason] = (band[result.reason] || 0) + 1; }
    return {
        n: count, mean: scores.reduce((a, b) => a + b, 0) / count, med: quantile(0.5), min: scores[0], p10: quantile(0.1), p25: quantile(0.25), p90: quantile(0.9), max: scores[count - 1],
        wins: results.filter(result => result.reason === 'won').length,
        near: scores.filter(score => score >= cfg.near).length,
        low: scores.filter(score => score < cfg.low).length,
        steps: results.reduce((sum, result) => sum + result.steps, 0) / count, deaths,
        bfs: results.some(result => result.bfs != null) ? 100 * results.reduce((sum, result) => sum + (result.bfs || 0), 0) / count : null,
    };
}

async function main() {
    const cfg = parseArgs(process.argv.slice(2));
    if (!cfg.model.length) die('usage: node bench.js --model=[label=]file[#key][@mode] ... [--episodes=200 --temps=0,0.5 --seed=1000000 --jobs=N]');
    let extraSafety = {};
    if (cfg.safetyOpts) { try { extraSafety = JSON.parse(cfg.safetyOpts); } catch (error) { die('--safetyOpts must be JSON: ' + error.message); } }
    const models = resolveModels(cfg.model, extraSafety, !!cfg.safetyFromConfig);
    if (!models.length) die('No usable models.');
    console.log(`Models (${models.length}):`);
    models.forEach((model, i) => console.log(`  [${i}] ${model.label}  mode=${model.tag}` +
        (model.mode === 'tailsafe' ? `  mask=${JSON.stringify(model.safetyOpts)}` : '') + (cfg.envFromModel ? `  env=${model.env.grid || cfg.grid}x${model.env.grid || cfg.grid} hunger=${model.env.hungerBase ?? cfg.hungerBase}+${model.env.hungerPerSegment ?? cfg.hungerPerSegment}*len` : '') +
        (model.storedEval ? `  storedEval mean=${Number(model.storedEval.mean).toFixed(1)} n=${model.storedEval.n}` : '') + (model.inputMask ? `  inputMask=${model.inputMask}` : '') + (model.trainedUpdates ? `  trainedUpdates=${model.trainedUpdates}` : '')));
    console.log(`Env ${cfg.grid}x${cfg.grid}, hunger ${cfg.hungerBase}+${cfg.hungerPerSegment}*len, ${cfg.episodes} episodes x temps [${cfg.temps}], seeds ${cfg.seed}..${cfg.seed + cfg.episodes - 1}, ${cfg.jobs} workers\n`);

    // one task per (episode, model, temperature), workers pull the next task as soon as they finish one
    const tasks = [];
    for (let ep = 0; ep < cfg.episodes; ep++)
        for (let mi = 0; mi < models.length; mi++)
            for (let ti = 0; ti < cfg.temps.length; ti++) tasks.push({ mi, ti, ep });

    const results = models.map(() => cfg.temps.map(() => []));    // results[modelIndex][temperatureIndex] = episode results
    const startTime = Date.now();
    await new Promise(resolve => {
        let nextTask = 0, finishedTasks = 0;
        const workers = [];
        const sendNextTask = worker => worker.postMessage(nextTask < tasks.length ? tasks[nextTask++] : null);
        const workerCount = Math.min(cfg.jobs, tasks.length);
        for (let i = 0; i < workerCount; i++) {
            const worker = new Worker(__filename, { workerData: { models, temps: cfg.temps, cfg } });
            workers.push(worker);
            worker.on('error', error => die('worker failed: ' + (error.stack || error)));
            worker.on('message', message => {
                if (message.type === 'result') {
                    const result = message.result;
                    results[result.mi][result.ti].push(result);
                    if (++finishedTasks % 5 === 0 || finishedTasks === tasks.length)
                        process.stderr.write(`\r  ${finishedTasks}/${tasks.length} episodes  (${((Date.now() - startTime) / 1000).toFixed(0)}s)   `);
                    if (finishedTasks === tasks.length) { workers.forEach(w => w.terminate()); resolve(); return; }
                }
                sendNextTask(worker);
            });
        }
    });
    process.stderr.write('\n\n');

    // ---------- report ----------
    const pad = (value, width) => String(value).padStart(width), oneDecimal = value => value.toFixed(1);
    const rows = [];
    models.forEach((model, mi) => cfg.temps.forEach((temperature, ti) => rows.push({ model, temperature, results: results[mi][ti], stats: stats(results[mi][ti], cfg) })));

    const header = `${'model'.padEnd(20)} ${'mode'.padEnd(11)} ${pad('T', 4)} ${pad('n', 4)} ${pad('mean', 6)} ${pad('med', 5)} ${pad('min', 5)} ${pad('p10', 5)} ${pad('p25', 5)} ${pad('p90', 5)} ${pad('max', 5)} ${pad('wins', 5)} ${pad('>=' + cfg.near, 6)} ${pad('<' + cfg.low, 5)} ${pad('steps', 7)} ${pad('bfs%', 5)}`;
    console.log(header); console.log('-'.repeat(header.length));
    for (const { model, temperature, stats: s } of rows)
        console.log(`${model.label.slice(0, 20).padEnd(20)} ${model.tag.padEnd(11)} ${pad(temperature, 4)} ${pad(s.n, 4)} ${pad(oneDecimal(s.mean), 6)} ${pad(s.med, 5)} ${pad(s.min, 5)} ${pad(s.p10, 5)} ${pad(s.p25, 5)} ${pad(s.p90, 5)} ${pad(s.max, 5)} ${pad(s.wins, 5)} ${pad(s.near, 6)} ${pad(s.low, 5)} ${pad(Math.round(s.steps), 7)} ${pad(s.bfs == null ? '-' : Math.round(s.bfs), 5)}`);

    for (const { model, temperature, stats: s } of rows)
        if (model.tag === 'mask' && s.bfs > 0) console.warn(`WARN ${model.label} T=${temperature}: BFS acted on ${s.bfs.toFixed(1)}% of moves, but this row should be mask-only. Check the mask options.`);

    const formatDeaths = deathCounts => ['starved', 'self', 'wall'].map(reason => deathCounts[reason] || 0).join('/');
    console.log(`\nDeaths by score band, starved/self/wall   (low <${cfg.low}, mid, late >=${cfg.late}; won counted in wins)`);
    for (const { model, temperature, stats: s } of rows)
        console.log(`${model.label.slice(0, 20).padEnd(20)} ${model.tag.padEnd(11)} T=${String(temperature).padEnd(4)} low ${formatDeaths(s.deaths.low).padEnd(9)} mid ${formatDeaths(s.deaths.mid).padEnd(9)} late ${formatDeaths(s.deaths.late)}`);

    if (cfg.worst > 0) {
        console.log(`\nLowest ${cfg.worst} episodes per row (replay with the seed)`);
        for (const { model, temperature, results: rowResults } of rows) {
            const worstEpisodes = rowResults.slice().sort((a, b) => a.score - b.score || a.seed - b.seed).slice(0, cfg.worst);
            console.log(`${model.label.slice(0, 20).padEnd(20)} ${model.tag.padEnd(11)} T=${String(temperature).padEnd(4)} ` +
                worstEpisodes.map(result => `seed ${result.seed}: ${result.score} (${result.reason}, ${result.steps} steps)`).join(' | '));
        }
    }

    if (cfg.json) {
        fs.writeFileSync(cfg.json, JSON.stringify({ cfg, rows: rows.map(row => ({ model: row.model.label, mode: row.model.tag, temp: row.temperature,
            episodes: row.results.sort((a, b) => a.ep - b.ep).map(({ ep, seed, score, steps, reason }) => ({ ep, seed, score, steps, reason })) })) }));
        console.log(`\nwrote ${cfg.json}`);
    }
}

if (isMainThread) main(); else workerMain();
