/*
PPO only: node export_weights.js ppoonly_best.json --key=ppo --filename=ppo_weights.js
*/

'use strict';
const fs = require('fs');
const args = process.argv.slice(2);

const keyArg = args.find(a => a.startsWith('--key='));
const key = keyArg ? keyArg.slice(6) : null;

const filenameArg = args.find(a => a.startsWith('--filename='));
const filename = filenameArg ? filenameArg.slice(11) : null;

if (key && !/^\w+$/.test(key)) {
    console.error('bad --key');
    process.exit(1);
}

if (filename && !filename.trim()) {
    console.error('bad --filename');
    process.exit(1);
}

const pos = args.filter(a => !a.startsWith('--'));

const [
    inFile,
    outFile = filename || (key
        ? `src/agent_weights_${key}.js`
        : 'src/agent_weights.js')
] = pos;

if (!inFile) {
    console.error('usage: node export_weights.js <weights.json> [out.js] [--key=ppo] [--filename=output.js]');
    process.exit(1);
}

const j = JSON.parse(fs.readFileSync(inFile, 'utf8'));

const slim = {
    format: j.format,
    obsDim: j.obsDim,
    actions: j.actions,
    env: j.env,
    eval: j.eval,
    config: j.config,
    actor: j.actor,
    critic: j.critic
};

const js = key
    ? `(window.SNAKE_AGENTS = window.SNAKE_AGENTS || {}).${key} = ${JSON.stringify(slim)};\n`
    : 'window.SNAKE_AGENT = ' + JSON.stringify(slim) + ';\n';

fs.writeFileSync(outFile, js);

console.log(
    `wrote ${outFile} (${(fs.statSync(outFile).size / 1024).toFixed(0)} KB), eval:`,
    j.eval
);