'use strict';
/**
 * PPO (clipped) trainer for Snake. Usage:
 *   node train.js                       # defaults (~4M env steps)
 *   node train.js --updates=500 --gridSize=15
 *   node train.js --init=weights_best.json   # warm start (fresh Adam state)
 *
 * Outputs: <out>_best.json (best greedy eval), <out>_latest.json
 */
const fs = require('fs');
const { SnakeEnv, OBS_DIM, ACTIONS, mulberry32, inputMaskIndices, maskedCopy, maskLogits,
        TAIL_IDX, AREA_IDX, APPLE_BASE } = require('./snake_env');
const { MLP, softmaxInto, sampleCategorical, PolicyAgent } = require('./nn');
const { TailSafety } = require('./tail_safety');

// ---------- config (every key can be overridden on the command line as --key=value) ----------
const cfg = {
    seed: 1,
    nEnvs: 16, nSteps: 128,            // batch = 2048 transitions per update
    updates: 2000,
    epochs: 4, minibatch: 256,
    lr: 3e-4, lrEndFrac: 0.1,          // linear decay to lr * lrEndFrac
    gamma: 0.999, lambda: 0.99, // tried gamma: 0.99, lambda: 0.95 previously | 0.997, lambda: 0.97 has wins
    clip: 0.2, entCoef: 0.01, vfCoef: 0.5,   // PPO clip range, entropy bonus, value-loss weight
    maxGradNorm: 0.5, targetKl: 0.03,
    curriculumScore: 100,   // switch on once the live mean score of the envs reaches this (stays on)
    rewardFood: 1.0, hungerBase: 100, hungerPerSegment: 4,
    selWinWeight: 100,      // checkpoint score = mean score + selWinWeight * win rate
    bfsHunger: 0.35, loopLimit: 2, preferApple: 1,   // TailSafety options (see tail_safety.js)
    bfsLenFrac: 0.6,
    rewardWin: 10, loopPenalty: 0.02,
    hardFrac: 0.1, hardScore: 560, hardLen: 150, hardCap: 500, ringEvery: 20, ringSize: 15,   // "hard start" pool, see below
    resetFrac: 0.5,         // share of episode restarts taken from the pool once on
    binWidth: 25, binCap: 200, snapProb: 0.005,   // length-binned snapshot pool
    hidden: 64,
    gridSize: 25,                      // 25 = the real game's board (500px / 20px)
    evalEvery: 100, evalEpisodes: 20,
    bigEvalEvery: 1000, bigEvalEpisodes: 50, 
    logEvery: 10,
    teachCoef: 0.1,         // weight of the safe-move auxiliary loss (only used with --safety=none; 0 = off)
    teachDecay: 0,          // fraction of training over which teachCoef decays to 0 (0 = constant)
    teachApple: 1,          // 1 = among tail-safe moves, prefer those that keep the apple reachable
    out: 'weights',
    safety: 'tailsafe',     // 'tailsafe' | 'tiers' | 'none'
    init: '',
    inputMask: '',
};
for (const arg of process.argv.slice(2)) {
    const match = /^--(\w+)=(.*)$/.exec(arg);
    if (!match || !(match[1] in cfg)) { console.error('Unknown/invalid arg:', arg); process.exit(1); }
    cfg[match[1]] = typeof cfg[match[1]] === 'number' ? Number(match[2]) : match[2];
}

const rng = mulberry32(cfg.seed);
const obsDim = OBS_DIM, actionCount = ACTIONS.length;
const envCount = cfg.nEnvs, stepsPerEnv = cfg.nSteps, batchSize = envCount * stepsPerEnv;
const maskedInputIndices = inputMaskIndices(cfg.inputMask);
const actorInput = new Float32Array(obsDim);       // actor's (masked) input; the critic keeps the full observation
const envOptions = { rows: cfg.gridSize, cols: cfg.gridSize, rewardWin: cfg.rewardWin, loopPenalty: cfg.loopPenalty,
                     rewardFood: cfg.rewardFood, hungerBase: cfg.hungerBase, hungerPerSegment: cfg.hungerPerSegment };
const safetyOptions = { bfsHunger: cfg.bfsHunger, loopLimit: cfg.loopLimit, preferApple: cfg.preferApple > 0,
                        bfsLenFrac: cfg.bfsLenFrac };

// ---------- networks (separate actor / critic) ----------
let actor = new MLP([obsDim, cfg.hidden, cfg.hidden, actionCount], rng, 0.01);  // tiny output gain -> approx uniform start policy
let critic = new MLP([obsDim, cfg.hidden, cfg.hidden, 1], rng, 1.0);
if (!['tailsafe', 'tiers', 'none'].includes(cfg.safety)) { console.error('--safety must be tailsafe, tiers or none'); process.exit(1); }
if (cfg.init) {
    const saved = JSON.parse(fs.readFileSync(cfg.init, 'utf8'));
    actor = MLP.fromJSON(saved.actor);
    critic = MLP.fromJSON(saved.critic);
    console.log('Warm-started from', cfg.init);
}


function savePayload(file, update, evalStats) {
    const payload = {
        format: 'snake-ppo-v1',
        obsDim,
        actions: ACTIONS,                 // relative to heading
        env: { rows: cfg.gridSize, cols: cfg.gridSize },
        trainedUpdates: update,
        eval: evalStats,
        config: cfg,
        actor: actor.toJSON(),
        critic: critic.toJSON()
    };
    fs.writeFileSync(file, JSON.stringify(payload));
}

// ---- where episodes restart from ----------
const isFreshStart = new Array(envCount).fill(true);   // was this episode a normal length-3 start?
const lengthBinPool = new Map();                       // length bin -> array of snapshots
let curriculumOn = false;

const hardPool = [];                                   // snapshots from shortly before an early death
const recentSnapshots = Array.from({ length: envCount }, () => []);   // per-env rolling snapshots feeding hardPool
function addToHardPool(snapshot) {
    if (hardPool.length < cfg.hardCap) hardPool.push(snapshot);
    else hardPool[Math.floor(rng() * hardPool.length)] = snapshot;
}

function maybeSnapshot(env) {
    if (rng() >= cfg.snapProb) return;
    const lengthBin = Math.floor(env.snake.length / cfg.binWidth);
    let binSnapshots = lengthBinPool.get(lengthBin);
    if (!binSnapshots) lengthBinPool.set(lengthBin, binSnapshots = []);
    const snapshot = env.snapshot();
    if (binSnapshots.length < cfg.binCap) binSnapshots.push(snapshot);
    else binSnapshots[Math.floor(rng() * binSnapshots.length)] = snapshot;
}

/** starts a new episode in env `envIndex`
 * sometimes from the hard pool, sometimes from the length pool, else from scratch */
function resetEnv(envIndex) {
    recentSnapshots[envIndex].length = 0; 
    if (tailSafeties) tailSafeties[envIndex].reset();
    if (hardPool.length > 0 && rng() < cfg.hardFrac) {
        isFreshStart[envIndex] = false;
        return envs[envIndex].restore(hardPool[Math.floor(rng() * hardPool.length)]);
    }
    if (curriculumOn && lengthBinPool.size > 0 && rng() < cfg.resetFrac) {
        const lengthBins = [...lengthBinPool.keys()];
        const binSnapshots = lengthBinPool.get(lengthBins[Math.floor(rng() * lengthBins.length)]);
        isFreshStart[envIndex] = false;
        return envs[envIndex].restore(binSnapshots[Math.floor(rng() * binSnapshots.length)]);
    }
    isFreshStart[envIndex] = true;
    return envs[envIndex].reset();
}

// ------- evaluation (greedy, fixed seeds so numbers are comparable) --------
function evaluate(episodes, seedBase = 777000) {
    const agent = new PolicyAgent(actor, null, maskedInputIndices);
    const scores = [], deathReasons = { wall: 0, self: 0, starved: 0, won: 0 };
    let totalSteps = 0;
    for (let episode = 0; episode < episodes; episode++) {
        const env = new SnakeEnv({ ...envOptions, seed: seedBase + episode });
        if (cfg.safety === 'tailsafe') { const episodeSafety = new TailSafety(safetyOptions); agent.maskFn = (obs, logits) => episodeSafety.applyLogits(env, obs, logits); }
        else agent.maskFn = cfg.safety === 'tiers' ? maskLogits : null;
        let obs = env.reset(), info = {};
        for (;;) {
            const result = env.step(agent.act(obs, true));
            if (result.done) { info = result.info; break; }
            obs = result.obs;
        }
        scores.push(info.score); totalSteps += info.steps; deathReasons[info.reason]++;
    }
    scores.sort((a, b) => a - b);
    return {
        meanScore: scores.reduce((a, b) => a + b, 0) / episodes,
        medianScore: scores[episodes >> 1], minScore: scores[0], maxScore: scores[episodes - 1],
        meanSteps: totalSteps / episodes, reasons: deathReasons, episodes,
        p10: scores[Math.floor(episodes * 0.1)]
    };
}

// ------- rollout buffers (one slot per env per step) -------
const bufObs = new Float32Array(batchSize * obsDim);
const bufAction = new Int32Array(batchSize);
const bufLogProb = new Float32Array(batchSize);
const bufValue = new Float32Array(batchSize);
const bufReward = new Float32Array(batchSize);
const bufDone = new Float32Array(batchSize);
const advantages = new Float32Array(batchSize);
const returns = new Float32Array(batchSize);

const envs = Array.from({ length: envCount }, (_, i) => new SnakeEnv({ ...envOptions, seed: cfg.seed * 1000 + i }));
const tailSafeties = cfg.safety === 'tailsafe' ? Array.from({ length: envCount }, () => new TailSafety(safetyOptions)) : null;
const maskLogitScratch = new Float32Array(actionCount);
/** Writes the allowed-move mask for env `envIndex` into allowedMovesScratch (1 = allowed). */
function fillAllowedMoves(envIndex, obs) {
    if (cfg.safety === 'tailsafe') tailSafeties[envIndex].mask(envs[envIndex], obs, allowedMovesScratch);
    else if (cfg.safety === 'tiers') {
        maskLogitScratch.fill(0); maskLogits(obs, maskLogitScratch);
        for (let action = 0; action < actionCount; action++) allowedMovesScratch[action] = maskLogitScratch[action] > -1e8 ? 1 : 0;
    } else allowedMovesScratch.fill(1);
}

const safeMoveLabel = new Uint8Array(actionCount);
/** teaching target for --safety=none: which moves a tail-safety mask would have allowed (1 = safe) */
function fillSafeMoveLabel(obs, out) {
    let anyTailSafe = false;
    for (let action = 0; action < actionCount; action++) { out[action] = obs[TAIL_IDX[action]] > 0.5 ? 1 : 0; if (out[action]) anyTailSafe = true; }
    if (anyTailSafe) {
        if (cfg.teachApple > 0) {                         // APPLE_BASE inputs are 1 when the apple is unreachable
            let someKeepApple = false;
            for (let action = 0; action < actionCount; action++) if (out[action] && obs[APPLE_BASE + action] < 0.999) someKeepApple = true;
            if (someKeepApple) for (let action = 0; action < actionCount; action++) if (out[action] && obs[APPLE_BASE + action] >= 0.999) out[action] = 0;
        }
        return out;
    }
    for (let action = 0; action < actionCount; action++) { out[action] = obs[AREA_IDX[action]] > 0 ? 1 : 0; if (out[action]) anyTailSafe = true; }
    if (!anyTailSafe) out.fill(1);
    return out;
}

const bufAllowedMoves = new Uint8Array(batchSize * actionCount);      // exact mask used at rollout time, replayed in the PPO update
const allowedMovesScratch = new Uint8Array(actionCount);
let currentObs = envs.map(env => env.reset());
const episodeReturn = new Float64Array(envCount);
const recent = { score: [], ret: [], len: [] };       // sliding window of last 100 episodes
const deaths = { wall: 0, self: 0, starved: 0, won: 0 };
function pushRecent(key, value) { recent[key].push(value); if (recent[key].length > 100) recent[key].shift(); }
const mean = values => (values.length ? values.reduce((x, y) => x + y, 0) / values.length : 0);

const probs = new Float32Array(actionCount);
const logitGrads = new Float32Array(actionCount);
const valueGrad = new Float32Array(1);
const obsScratch = new Float32Array(obsDim);
const sampleOrder = Int32Array.from({ length: batchSize }, (_, i) => i);

let adamStepCount = 0, totalSteps = 0, bestEval = -Infinity, bestBig = -Infinity, lastUpdate = 0;
const startTime = Date.now();


process.on('SIGINT', () => {
    console.log('\nSIGINT: saving latest weights...');
    savePayload(`${cfg.out}_latest.json`, lastUpdate, null);
    process.exit(0);
});

for (let update = 1; update <= cfg.updates; update++) {
    lastUpdate = update;
    const progress = (update - 1) / cfg.updates;
    const learningRate = cfg.lr * (1 - progress * (1 - cfg.lrEndFrac));
    const teachNow = cfg.safety === 'none'
        ? cfg.teachCoef * (cfg.teachDecay > 0 ? Math.max(0, 1 - progress / cfg.teachDecay) : 1) : 0;

    // ----- collect rollout -----
    for (let step = 0; step < stepsPerEnv; step++) {
        for (let envIndex = 0; envIndex < envCount; envIndex++) {
            const slot = step * envCount + envIndex;
            const obs = currentObs[envIndex];
            bufObs.set(obs, slot * obsDim);

            const logits = actor.forward(maskedCopy(obs, maskedInputIndices, actorInput));
            fillAllowedMoves(envIndex, obs);
            for (let action = 0; action < actionCount; action++) {
                bufAllowedMoves[slot * actionCount + action] = allowedMovesScratch[action];
                if (!allowedMovesScratch[action]) logits[action] = -1e9;
            }
            softmaxInto(logits, probs);
            const action = sampleCategorical(probs, rng);
            bufAction[slot] = action;
            bufLogProb[slot] = Math.log(probs[action] + 1e-12);
            bufValue[slot] = critic.forward(obs)[0];

            const result = envs[envIndex].step(action);
            bufReward[slot] = result.reward;
            bufDone[slot] = result.done ? 1 : 0;
            episodeReturn[envIndex] += result.reward;
            
            if (result.done) {
                if (isFreshStart[envIndex] && result.info.reason !== 'won' && result.info.score < cfg.hardScore && recentSnapshots[envIndex].length) {
                    addToHardPool(recentSnapshots[envIndex][0]);                          // about ringEvery*ringSize steps before death
                    addToHardPool(recentSnapshots[envIndex][recentSnapshots[envIndex].length >> 1]);
                }
                if (isFreshStart[envIndex]) {                       // only fresh starts feed the headline stats
                    pushRecent('score', result.info.score);
                    pushRecent('ret', episodeReturn[envIndex]);
                    pushRecent('len', result.info.steps);
                }
                deaths[result.info.reason]++;
                episodeReturn[envIndex] = 0;
                currentObs[envIndex] = resetEnv(envIndex);
            } else {
                if (isFreshStart[envIndex] && envs[envIndex].snake.length < cfg.hardLen && envs[envIndex].steps % cfg.ringEvery === 0) {
                    recentSnapshots[envIndex].push(envs[envIndex].snapshot());
                    if (recentSnapshots[envIndex].length > cfg.ringSize) recentSnapshots[envIndex].shift();
                }
                maybeSnapshot(envs[envIndex]);
                currentObs[envIndex] = result.obs;
            }
        }
    }
    totalSteps += batchSize;
    if (!curriculumOn && mean(envs.map(env => env.score)) >= cfg.curriculumScore) {
        curriculumOn = true;
        console.log(`  curriculum ON at update ${update} (${lengthBinPool.size} length bins in pool)`);
    }

    // ----- hah, GAE (generalised advantage estimation) ----
    const bootstrapValues = new Float32Array(envCount);       // value of the state after the last rollout step
    for (let envIndex = 0; envIndex < envCount; envIndex++) bootstrapValues[envIndex] = critic.forward(currentObs[envIndex])[0];
    for (let envIndex = 0; envIndex < envCount; envIndex++) {
        let lastAdvantage = 0;
        for (let step = stepsPerEnv - 1; step >= 0; step--) {
            const slot = step * envCount + envIndex;
            const nonTerminal = 1 - bufDone[slot];
            const nextValue = step === stepsPerEnv - 1 ? bootstrapValues[envIndex] : bufValue[slot + envCount];
            const delta = bufReward[slot] + cfg.gamma * nextValue * nonTerminal - bufValue[slot];
            lastAdvantage = delta + cfg.gamma * cfg.lambda * nonTerminal * lastAdvantage;
            advantages[slot] = lastAdvantage;
            returns[slot] = lastAdvantage + bufValue[slot];
        }
    }

    // ---- PPO epochs -----
    let lastEpochKl = 0, entropySum = 0, valueLossSum = 0, unsafeMassSum = 0, statCount = 0, epochsRun = 0;
    for (let epoch = 0; epoch < cfg.epochs; epoch++) {
        for (let i = batchSize - 1; i > 0; i--) {                   // fisher-yates
            const j = Math.floor(rng() * (i + 1));
            const swap = sampleOrder[i]; sampleOrder[i] = sampleOrder[j]; sampleOrder[j] = swap;
        }
        let epochKlSum = 0, epochSampleCount = 0;
        for (let batchStart = 0; batchStart + cfg.minibatch <= batchSize; batchStart += cfg.minibatch) {
            const minibatchSize = cfg.minibatch;
            let advantageMean = 0, advantageVariance = 0;
            for (let k = 0; k < minibatchSize; k++) advantageMean += advantages[sampleOrder[batchStart + k]];
            advantageMean /= minibatchSize;
            for (let k = 0; k < minibatchSize; k++) { const deviation = advantages[sampleOrder[batchStart + k]] - advantageMean; advantageVariance += deviation * deviation; }
            const advantageStd = Math.sqrt(advantageVariance / minibatchSize) + 1e-8;

            actor.zeroGrad(); critic.zeroGrad();
            for (let k = 0; k < minibatchSize; k++) {
                const sample = sampleOrder[batchStart + k];
                const obsOffset = sample * obsDim;
                for (let j = 0; j < obsDim; j++) obsScratch[j] = bufObs[obsOffset + j];

                // actor
                const logits = actor.forward(maskedCopy(obsScratch, maskedInputIndices, actorInput));
                for (let action = 0; action < actionCount; action++) if (!bufAllowedMoves[sample * actionCount + action]) logits[action] = -1e9;
                softmaxInto(logits, probs);
                const takenAction = bufAction[sample];
                const newLogProb = Math.log(probs[takenAction] + 1e-12);
                const ratio = Math.exp(newLogProb - bufLogProb[sample]);
                const normalizedAdvantage = (advantages[sample] - advantageMean) / advantageStd;
                let entropy = 0;
                for (let action = 0; action < actionCount; action++) entropy -= probs[action] * Math.log(probs[action] + 1e-12);

                const isClipped = (normalizedAdvantage >= 0 && ratio > 1 + cfg.clip) || (normalizedAdvantage < 0 && ratio < 1 - cfg.clip);
                const lossGradWrtLogProb = isClipped ? 0 : -normalizedAdvantage * ratio;
                for (let action = 0; action < actionCount; action++) {
                    logitGrads[action] = lossGradWrtLogProb * ((action === takenAction ? 1 : 0) - probs[action])
                        + cfg.entCoef * probs[action] * (Math.log(probs[action] + 1e-12) + entropy);
                }

                if (cfg.safety === 'none') {
                    fillSafeMoveLabel(obsScratch, safeMoveLabel);                 // from the full observation, not the actor's masked copy
                    let safeProbMass = 0;
                    for (let action = 0; action < actionCount; action++) if (safeMoveLabel[action]) safeProbMass += probs[action];
                    safeProbMass = Math.max(safeProbMass, 1e-6);
                    unsafeMassSum += 1 - safeProbMass;                   // logged even when teachNow = 0, so baselines are comparable
                    if (teachNow > 0) {
                        for (let action = 0; action < actionCount; action++) {
                            logitGrads[action] += teachNow * (probs[action] - (safeMoveLabel[action] ? probs[action] / safeProbMass : 0));
                        }
                    }
                }
                actor.backward(logitGrads);

                // critic
                const value = critic.forward(obsScratch)[0];
                valueGrad[0] = cfg.vfCoef * (value - returns[sample]);
                critic.backward(valueGrad);

                epochKlSum += (ratio - 1) - Math.log(ratio); epochSampleCount++;
                entropySum += entropy;
                valueLossSum += 0.5 * (value - returns[sample]) * (value - returns[sample]);
                statCount++;
            }

            // global grad-norm clipping across actor+critic, then mean over minibatch
            const gradNorm = Math.sqrt(actor.gradSqNorm() + critic.gradSqNorm()) / minibatchSize;
            const gradScale = Math.min(1, cfg.maxGradNorm / (gradNorm + 1e-12)) / minibatchSize;
            adamStepCount++;
            actor.adamStep(learningRate, gradScale, adamStepCount);
            critic.adamStep(learningRate, gradScale, adamStepCount);
        }
        epochsRun++;
        const epochKl = epochKlSum / Math.max(1, epochSampleCount);
        lastEpochKl = epochKl;
        if (epochKl > cfg.targetKl * 1.5) break;            // policy moved too far = stop early
    }

    // ----- logging / eval / save -----
    const selectionScore = evalStats => evalStats.meanScore + cfg.selWinWeight * evalStats.reasons.won / evalStats.episodes;
    if (update % cfg.logEvery === 0 || update === 1) {
        const stepsPerSecond = Math.round(totalSteps / ((Date.now() - startTime) / 1000));
        console.log(
            `upd ${String(update).padStart(5)} | steps ${(totalSteps / 1e6).toFixed(2)}M | ` +
            `score ${mean(recent.score).toFixed(2)} (max ${Math.max(0, ...recent.score)}) | ` +
            `len ${mean(recent.len).toFixed(0)} | ret ${mean(recent.ret).toFixed(2)} | ` +
            `H ${(entropySum / statCount).toFixed(3)} | kl ${lastEpochKl.toFixed(4)} | ep ${epochsRun} | ` +
            `vl ${(valueLossSum / statCount).toFixed(4)} | ${stepsPerSecond} sps | ` +
            `hard ${hardPool.length} won ${deaths.won} |` +
            `unsafe ${(unsafeMassSum / statCount).toFixed(3)} | ` 
        );
    }
    if (update % cfg.bigEvalEvery === 0 || update === cfg.updates) {
        const bigEval = evaluate(cfg.bigEvalEpisodes, 900000);
        const score = selectionScore(bigEval);
        const isBetter = score > bestBig;
        if (isBetter) { bestBig = score; savePayload(`${cfg.out}_bestbig.json`, update, bigEval); }
        console.log(`  [BIG eval x${cfg.bigEvalEpisodes}, fresh seeds] mean ${bigEval.meanScore.toFixed(1)} ` +
            `median ${bigEval.medianScore} min ${bigEval.minScore} max ${bigEval.maxScore} p10 ${bigEval.p10} ` +
            `wins ${bigEval.reasons.won} sel ${score.toFixed(1)} deaths ${JSON.stringify(bigEval.reasons)}${isBetter ? '  * new best (big)' : ''}`);
    }
    else if (update % cfg.evalEvery === 0 || update === cfg.updates) {
        const quickEval = evaluate(cfg.evalEpisodes);
        const score = selectionScore(quickEval);
        const improved = score > bestEval;
        if (improved) { bestEval = score; savePayload(`${cfg.out}_best.json`, update, quickEval); }
        savePayload(`${cfg.out}_latest.json`, update, quickEval);
        console.log(`  [eval greedy x${cfg.evalEpisodes}] mean ${quickEval.meanScore.toFixed(1)} median ${quickEval.medianScore} ` +
            `min ${quickEval.minScore} max ${quickEval.maxScore} steps ${quickEval.meanSteps.toFixed(0)} p10 ${quickEval.p10} ` +
            `sel ${score.toFixed(1)} deaths ${JSON.stringify(quickEval.reasons)}${improved ? '  * new best' : ''}`);
    }
}
savePayload(`${cfg.out}_latest.json`, cfg.updates, null);
console.log('Done. Best eval selection score:', bestEval.toFixed(2));
