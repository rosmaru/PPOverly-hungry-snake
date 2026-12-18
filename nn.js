'use strict';
/**
 * Minimal dependency-free MLP (tanh hidden layers, linear output) with manual
 * backprop and Adam. Weights are plain Float32Arrays, row-major:
 * weights[layer][outputIndex * inputSize + inputIndex].
 * Browser-safe: no Node APIs, so the same file can run the trained policy and
 * expose weights / biases / activations for visualization later.
 */

/** one standard-normal sample (box-muller) drawn from the uniform rng */
function randn(rng) {
    let u = 0;
    while (u === 0) u = rng();
    const v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

class MLP {
    /**
     * sizes = [inputs, hidden..., outputs]. Pass an rng to randomise the weights
     * pass null to leave them zero (fromJSON then fills them in)
     * outputGain scales the last layer's initial weights (a tiny gain gives a ~uniform starting policy)
     */
    constructor(sizes, rng = null, outputGain = 1) {
        this.sizes = sizes;
        this.layerCount = sizes.length - 1;           // number of weight matrices

        this.weights = [];                            // weights[layer]: flat [outputSize * inputSize]
        this.biases = [];                             // biases[layer]:  [outputSize]
        this.weightGrads = [];                        // gradients, accumulated by backward()
        this.biasGrads = [];

        // Adam optimiser state: running average of the gradient and of its square
        this.weightFirstMoment = [];
        this.weightSecondMoment = [];
        this.biasFirstMoment = [];
        this.biasSecondMoment = [];

        this.activations = new Array(this.layerCount + 1).fill(null);   // activations[0] = input reference
        this.preActivationGrads = [];                 // scratch space for backward()
        this.inputGrads = [];

        for (let layer = 0; layer < this.layerCount; layer++) {
            const inputSize = sizes[layer], outputSize = sizes[layer + 1];
            const gain = layer === this.layerCount - 1 ? outputGain : 1;
            const initialStd = gain / Math.sqrt(inputSize);
            const layerWeights = new Float32Array(inputSize * outputSize);
            if (rng) for (let i = 0; i < layerWeights.length; i++) layerWeights[i] = randn(rng) * initialStd;
            this.weights.push(layerWeights);
            this.biases.push(new Float32Array(outputSize));
            this.weightGrads.push(new Float32Array(inputSize * outputSize));
            this.biasGrads.push(new Float32Array(outputSize));
            this.weightFirstMoment.push(new Float32Array(inputSize * outputSize));
            this.weightSecondMoment.push(new Float32Array(inputSize * outputSize));
            this.biasFirstMoment.push(new Float32Array(outputSize));
            this.biasSecondMoment.push(new Float32Array(outputSize));
            this.activations[layer + 1] = new Float32Array(outputSize);
            this.preActivationGrads.push(new Float32Array(outputSize));
            this.inputGrads.push(new Float32Array(inputSize));
        }
    }

    /** runs the network on 'input', every layer's activations are kept for backward() and for visualization */
    forward(input) {
        this.activations[0] = input;
        for (let layer = 0; layer < this.layerCount; layer++) {
            const inputSize = this.sizes[layer], outputSize = this.sizes[layer + 1];
            const layerWeights = this.weights[layer], layerBiases = this.biases[layer];
            const layerInput = this.activations[layer], layerOutput = this.activations[layer + 1];
            const isOutputLayer = layer === this.layerCount - 1;
            for (let output = 0; output < outputSize; output++) {
                let sum = layerBiases[output];
                const rowOffset = output * inputSize;
                for (let i = 0; i < inputSize; i++) sum += layerWeights[rowOffset + i] * layerInput[i];
                layerOutput[output] = isOutputLayer ? sum : Math.tanh(sum);
            }
        }
        return this.activations[this.layerCount];
    }

    /** accumulates gradients for the sample of the most recent forward(). outputGrad = dLoss/dOutput */
    backward(outputGrad) {
        let upstreamGrad = outputGrad;
        for (let layer = this.layerCount - 1; layer >= 0; layer--) {
            const inputSize = this.sizes[layer], outputSize = this.sizes[layer + 1];
            const layerOutput = this.activations[layer + 1], layerInput = this.activations[layer];
            const preActivationGrad = this.preActivationGrads[layer];
            const layerWeights = this.weights[layer];
            const weightGrad = this.weightGrads[layer], biasGrad = this.biasGrads[layer];

            const isOutputLayer = layer === this.layerCount - 1;
            for (let output = 0; output < outputSize; output++) {
                preActivationGrad[output] = isOutputLayer
                    ? upstreamGrad[output]
                    : upstreamGrad[output] * (1 - layerOutput[output] * layerOutput[output]);   // tanh derivative
            }

            for (let output = 0; output < outputSize; output++) {
                const grad = preActivationGrad[output];
                biasGrad[output] += grad;
                const rowOffset = output * inputSize;
                for (let i = 0; i < inputSize; i++) weightGrad[rowOffset + i] += grad * layerInput[i];
            }

            if (layer > 0) {                          // pass the gradient on to the previous layer
                const inputGrad = this.inputGrads[layer];
                inputGrad.fill(0);
                for (let output = 0; output < outputSize; output++) {
                    const grad = preActivationGrad[output], rowOffset = output * inputSize;
                    for (let i = 0; i < inputSize; i++) inputGrad[i] += layerWeights[rowOffset + i] * grad;
                }
                upstreamGrad = inputGrad;
            }
        }
    }

    zeroGrad() {
        for (let layer = 0; layer < this.layerCount; layer++) {
            this.weightGrads[layer].fill(0);
            this.biasGrads[layer].fill(0);
        }
    }

    /** sum of squared gradients over every weight and bias (used for global gradient clipping) */
    gradSqNorm() {
        let sum = 0;
        for (let layer = 0; layer < this.layerCount; layer++) {
            const weightGrad = this.weightGrads[layer], biasGrad = this.biasGrads[layer];
            for (let i = 0; i < weightGrad.length; i++) sum += weightGrad[i] * weightGrad[i];
            for (let i = 0; i < biasGrad.length; i++) sum += biasGrad[i] * biasGrad[i];
        }
        return sum;
    }

    /** Adam update using gradients * gradScale * step = 1-based step counter */
    adamStep(learningRate, gradScale, step) {
        const beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8;
        const correction1 = 1 - Math.pow(beta1, step), correction2 = 1 - Math.pow(beta2, step);
        const updateParameters = (parameters, grads, firstMoment, secondMoment) => {
            for (let i = 0; i < parameters.length; i++) {
                const grad = grads[i] * gradScale;
                firstMoment[i] = beta1 * firstMoment[i] + (1 - beta1) * grad;
                secondMoment[i] = beta2 * secondMoment[i] + (1 - beta2) * grad * grad;
                parameters[i] -= learningRate * (firstMoment[i] / correction1) / (Math.sqrt(secondMoment[i] / correction2) + epsilon);
            }
        };
        for (let layer = 0; layer < this.layerCount; layer++) {
            updateParameters(this.weights[layer], this.weightGrads[layer], this.weightFirstMoment[layer], this.weightSecondMoment[layer]);
            updateParameters(this.biases[layer], this.biasGrads[layer], this.biasFirstMoment[layer], this.biasSecondMoment[layer]);
        }
    }

    toJSON() {
        const roundTo8Digits = value => +value.toPrecision(8);
        return {
            sizes: this.sizes,
            activation: 'tanh',
            weights: this.weights.map(layerWeights => Array.from(layerWeights, roundTo8Digits)),   // layer l: flat [outputSize * inputSize], row-major
            biases: this.biases.map(layerBiases => Array.from(layerBiases, roundTo8Digits))
        };
    }

    static fromJSON(json) {
        const mlp = new MLP(json.sizes, null);
        for (let layer = 0; layer < mlp.layerCount; layer++) {
            mlp.weights[layer].set(json.weights[layer]);
            mlp.biases[layer].set(json.biases[layer]);
        }
        return mlp;
    }
}

/** turns raw logits into probabilities */
function softmaxInto(logits, out) {
    let largest = -Infinity;
    for (let i = 0; i < logits.length; i++) if (logits[i] > largest) largest = logits[i];
    let sum = 0;
    for (let i = 0; i < logits.length; i++) { out[i] = Math.exp(logits[i] - largest); sum += out[i]; }
    for (let i = 0; i < logits.length; i++) out[i] /= sum;
    return out;
}

/** picks an index with the given probabilities */
function sampleCategorical(probabilities, rng) {
    const draw = rng();
    let cumulative = 0;
    for (let i = 0; i < probabilities.length; i++) {
        cumulative += probabilities[i];
        if (draw < cumulative) return i;
    }
    return probabilities.length - 1;
}

/** inference wrapper around a trained actor network. */
class PolicyAgent {
    constructor(actor, maskFn = null, maskedInputIndices = null) {
        this.actor = actor;
        this.maskFn = maskFn;                           // optional (obs, logits) => void, removes disallowed moves
        this.maskedInputIndices = maskedInputIndices;   // inputs zeroed for the actor only
        this.inputBuffer = new Float32Array(actor.sizes[0]);
        this.actionProbabilities = new Float32Array(actor.sizes[actor.layerCount]);
    }

    /** returns the chosen action: the most likely one when greedy, otherwise a sample */
    act(obs, greedy = true, rng = Math.random) {
        let actorInput = obs;
        if (this.maskedInputIndices && this.maskedInputIndices.length) {
            actorInput = this.inputBuffer;
            actorInput.set(obs);
            for (const index of this.maskedInputIndices) actorInput[index] = 0;
        }
        const logits = this.actor.forward(actorInput);
        if (this.maskFn) this.maskFn(obs, logits);      // the safety mask still gets the full observation
        softmaxInto(logits, this.actionProbabilities);
        if (!greedy) return sampleCategorical(this.actionProbabilities, rng);
        let bestAction = 0;
        for (let i = 1; i < this.actionProbabilities.length; i++) {
            if (this.actionProbabilities[i] > this.actionProbabilities[bestAction]) bestAction = i;
        }
        return bestAction;
    }

    static fromJSON(json, maskFn = null, maskedInputIndices = null) {
        return new PolicyAgent(MLP.fromJSON(json.actor), maskFn, maskedInputIndices);
    }
}

const snakeNNExports = { MLP, PolicyAgent, softmaxInto, sampleCategorical, randn };
if (typeof module !== 'undefined' && module.exports) module.exports = snakeNNExports;
else globalThis.SnakeNN = snakeNNExports;