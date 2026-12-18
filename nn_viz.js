'use strict';
/**
 * NetworkViz: draws an MLP as a classic left-to-right layered graph on a canvas.
 * Depends on nn.js (for softmaxInto).
 *
 *   nodes : fill = live activation. Almost transparent at 0, warm red for positive, blue for negative.
 *           (actor output nodes show softmax probabilities, the critic shows V(s))
 *   ring  : the node's bias. Pink = positive, violet = negative, thiccker = larger magnitude.
 *   edges : pink = positive, violet = negative.
 *           "signal"  view (default) -> strength = |weight x input activation| for the current step
 *           "weights" view           -> strength = |weight| (normalised per layer), static and cached
 *
 * Click any panel to switch every panel between the two views.
 * Activations are read from the MLP, which keeps them after every forward call.
 *
 * Input nodes can be arranged in labelled groups (options.inputGroups). Groups only change where
 * nodes are drawn on a canvas, the network's real input order is untouched.
 */

// ---- colors (RGB) -------------------------------------------------------
const COLOR_POSITIVE_ACTIVATION = [255, 64, 64];    // warm red
const COLOR_NEGATIVE_ACTIVATION = [ 65, 105, 225];   // navy blue
const COLOR_POSITIVE_WEIGHT = [247, 200, 214];      // pink   (weights and biases)
const COLOR_NEGATIVE_WEIGHT = [156, 201, 240];      // violet (weights and biases)

// backing drawn behind each node so edges don't show through its middle
// it should match the panel's on-screen color, .nn-panel is rgba(78,78,78,0.8) gray
// change this if the panel color in snake.css changes
const COLOR_NODE_BACKING = [113, 113, 113];

// text colors
const TEXT_STRONG = '#ffffff';
const TEXT_NORMAL = 'rgba(255,255,255,0.88)';
const TEXT_MUTED = 'rgba(255,255,255,0.72)';

const FONT_FAMILY = "'Atkinson Hyperlegible', system-ui, sans-serif";

// ---- layout / drawing constants ----------------------------------------
const PANEL_TOP_MARGIN = 80;
const PANEL_BOTTOM_MARGIN = 74; //60 without dropdown
const PANEL_RIGHT_MARGIN = 104;            // room for output labels
const PANEL_SIDE_PADDING = 16;
const GROUP_HEADER_ROWS = 1.25;            // vertical space for a group title, in node-spacing units
const GROUP_GAP_ROWS = 0.45;               // extra space between groups, in node-spacing units
const MAX_NODE_SPACING = 64;
const MIN_NODE_RADIUS = 2.2;
const MAX_NODE_RADIUS = 9;
const NODE_RADIUS_PER_SPACING = 0.42;
const OUTPUT_NODE_RADIUS_FACTOR = 2.2;
const MAX_OUTPUT_NODE_RADIUS = 14;
const INPUT_LABEL_FONT_SIZE = 10.5;
const MIN_READABLE_LABEL_SPACING = 7;
const MIN_NODE_ALPHA = 0.05;               // almost transparent when the activation is 0

const EDGE_STRENGTH_LEVELS = 8;            // edges are bucketed into this many opacity/width levels
const MIN_VISIBLE_EDGE_STRENGTH = 0.05;    // weaker edges (relative to the layer's strongest) are not drawn
const hexToRgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));

function rgbaString(color, alpha) {
    return `rgba(${color[0]},${color[1]},${color[2]},${alpha})`;
}

/** almost transparent at 0, warm red when positive, blue when negative, opaque at |value| >= 1 */
function activationFillStyle(activationValue) {
    const strength = Math.min(1, Math.abs(activationValue));
    const alpha = MIN_NODE_ALPHA + (1 - MIN_NODE_ALPHA) * Math.pow(strength, 0.8);
    const color = activationValue >= 0 ? COLOR_POSITIVE_ACTIVATION : COLOR_NEGATIVE_ACTIVATION;
    return rgbaString(color, alpha.toFixed(3));
}

class NetworkViz {
    /**
     * @param canvas  the <canvas> to draw on
     * @param options {
     *   mlp, title,
     *   inputGroups: [{ title, items: [{ inputIndex, label }] }]   (optional)
     *   outputLabels: ['STRAIGHT', ...],
     *   outputKind: 'softmax' | 'value',
     *   valueScale: number (critic only: V(s) at which the output node is nearly fully colored),
     *   ringLegend: [[text, '#rrggbb'], ...]   (optional: decision-ring colors listed in the footer)
     * }
     */
    constructor(canvas, options) {
        this.canvas = canvas;
        this.context = canvas.getContext('2d');
        this.mlp = options.mlp;
        this.title = options.title || '';
        this.inputGroups = options.inputGroups || [];
        this.outputLabels = options.outputLabels || [];
        this.outputKind = options.outputKind || 'softmax';
        this.valueScale = options.valueScale || 30;
        this.ringLegend = options.ringLegend || [];

        this.edgeMode = NetworkViz.EDGE_MODE_SIGNAL;
        this.info = { chosenAction: -1, statusText: '', chosenColor: null, blocked: [false, false, false] };
        this.isHidden = false;
        this.edgeCacheIsStale = true;
        this.edgeCacheCanvas = document.createElement('canvas');
        this.edgeCacheContext = this.edgeCacheCanvas.getContext('2d');
        this.zeroVectorsBySize = {};
        this.scanWeights();

        NetworkViz.instances.push(this);
        canvas.addEventListener('click', () => NetworkViz.toggleAllEdgeModes());
        if (typeof ResizeObserver !== 'undefined') {
            new ResizeObserver(() => this.resize()).observe(canvas);
        }
        this.resize();
    }

    /** looks at the current weights once to find the largest ones (to normalise edge strength and ring width) and for probability buffer. */
    scanWeights() {
        this.outputProbabilities = new Float32Array(this.mlp.sizes[this.layerCount]);
        this.largestWeightPerLayer = this.weights.map(layerWeights => {
            let largest = 1e-9;
            for (let i = 0; i < layerWeights.length; i++) largest = Math.max(largest, Math.abs(layerWeights[i]));
            return largest;
        });
        this.largestBias = 1e-9;
        for (const layerBiases of this.biases) for (let i = 0; i < layerBiases.length; i++) this.largestBias = Math.max(this.largestBias, Math.abs(layerBiases[i]));
    }

    /** swap the displayed network */
    setMlp(mlp) {
        if (this.mlp === mlp) return;
        this.mlp = mlp;
        this.scanWeights();
        this.edgeCacheIsStale = true;
        if (this.width) this.computeLayout();
    }

    // names for the MLP's parameters 
    get layerCount() { return this.mlp.layerCount; }          // number of weight matrices
    get weights() { return this.mlp.weights; }                // weights[layer][outputIndex * inputCount + inputIndex]
    get biases() { return this.mlp.biases; }                  // biases[layer][outputIndex]
    get activations() { return this.mlp.activations; }        // activations[0] = input vector, activations[layerCount] = output

    static toggleAllEdgeModes() {
        for (const viz of NetworkViz.instances) {
            viz.edgeMode = viz.edgeMode === NetworkViz.EDGE_MODE_WEIGHTS
                ? NetworkViz.EDGE_MODE_SIGNAL
                : NetworkViz.EDGE_MODE_WEIGHTS;
            viz.edgeCacheIsStale = true;
            viz.render();
        }
    }

    // ------------------------------------------------------------------
    // Sizing and layout
    // ------------------------------------------------------------------
    resize() {
        const canvasRectangle = this.canvas.getBoundingClientRect();
        this.width = canvasRectangle.width;
        this.height = canvasRectangle.height;
        this.isHidden = this.width < 60 || this.height < 60;
        if (this.isHidden) return;

        const pixelRatio = window.devicePixelRatio || 1;
        for (const drawingSurface of [this.canvas, this.edgeCacheCanvas]) {
            drawingSurface.width = Math.round(this.width * pixelRatio);
            drawingSurface.height = Math.round(this.height * pixelRatio);
        }
        this.context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
        this.edgeCacheContext.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

        this.computeLayout();
        this.edgeCacheIsStale = true;
        this.render();
    }

    /** works out where every column (layerX) and node (nodeY) is drawn, plus node radii and group title positions */
    computeLayout() {
        const layerSizes = this.mlp.sizes;
        const layerTotal = layerSizes.length;
        const usableHeight = this.height - PANEL_TOP_MARGIN - PANEL_BOTTOM_MARGIN;

        // input column: nodes are stacked group by group, each group with a title row above it
        const inputCount = layerSizes[0];
        const groupCount = this.inputGroups.length;
        const inputRowTotal = groupCount > 0
            ? inputCount + groupCount * GROUP_HEADER_ROWS + (groupCount - 1) * GROUP_GAP_ROWS
            : inputCount;
        const inputSpacing = Math.min(usableHeight / inputRowTotal, MAX_NODE_SPACING);
        this.inputSpacing = inputSpacing;

        // one shared radius for input and hidden nodes, set by the most crowded hidden layer
        let tightestHiddenSpacing = Infinity;
        for (let layerIndex = 1; layerIndex < layerTotal - 1; layerIndex++) {
            tightestHiddenSpacing = Math.min(tightestHiddenSpacing, usableHeight / layerSizes[layerIndex], MAX_NODE_SPACING);
        }
        if (!isFinite(tightestHiddenSpacing)) tightestHiddenSpacing = inputSpacing;
        const nodeRadius = Math.max(MIN_NODE_RADIUS, Math.min(MAX_NODE_RADIUS, tightestHiddenSpacing * NODE_RADIUS_PER_SPACING));
        const outputNodeRadius = Math.min(MAX_OUTPUT_NODE_RADIUS, nodeRadius * OUTPUT_NODE_RADIUS_FACTOR);
        this.nodeRadiusPerLayer = layerSizes.map((_, layerIndex) => layerIndex === layerTotal - 1 ? outputNodeRadius : nodeRadius);

        // input column sits far enough right to leave room for the longest input label
        this.context.font = `${INPUT_LABEL_FONT_SIZE}px ${FONT_FAMILY}`;
        let widestLabel = 0;
        for (const group of this.inputGroups) {
            for (const item of group.items) {
                widestLabel = Math.max(widestLabel, this.context.measureText(item.label).width);
            }
        }
        const labelColumnWidth = widestLabel > 0 ? widestLabel + 6 : 0;
        const inputColumnX = PANEL_SIDE_PADDING + labelColumnWidth + nodeRadius + 10;
        const columnSpanWidth = Math.max(40, this.width - inputColumnX - PANEL_RIGHT_MARGIN);
        this.layerX = layerSizes.map((_, layerIndex) => inputColumnX + columnSpanWidth * layerIndex / (layerTotal - 1));
        this.columnSpacing = columnSpanWidth / (layerTotal - 1);
        this.nodeY = [];
        this.groupTitleY = [];
        for (let layerIndex = 0; layerIndex < layerTotal; layerIndex++) {
            const nodeCount = layerSizes[layerIndex];
            const yPositions = new Float32Array(nodeCount);

            if (layerIndex === 0 && groupCount > 0) {
                let cursorY = PANEL_TOP_MARGIN;
                for (const group of this.inputGroups) {
                    this.groupTitleY.push(cursorY + GROUP_HEADER_ROWS * inputSpacing * 0.6);
                    cursorY += GROUP_HEADER_ROWS * inputSpacing;
                    for (const item of group.items) {
                        yPositions[item.inputIndex] = cursorY + inputSpacing / 2;
                        cursorY += inputSpacing;
                    }
                    cursorY += GROUP_GAP_ROWS * inputSpacing;
                }
            } else {
                const spacing = Math.min(usableHeight / nodeCount, MAX_NODE_SPACING);
                const firstNodeY = PANEL_TOP_MARGIN + (usableHeight - spacing * nodeCount) / 2;
                for (let nodeIndex = 0; nodeIndex < nodeCount; nodeIndex++) {
                    yPositions[nodeIndex] = firstNodeY + spacing * (nodeIndex + 0.5);
                }
            }
            this.nodeY.push(yPositions);
        }
    }

    zeroVector(size) {
        return this.zeroVectorsBySize[size] || (this.zeroVectorsBySize[size] = new Float32Array(size));
    }

    // ------------------------------------------------------------------
    // Rendering
    // ------------------------------------------------------------------
    render(newInfo) {
        if (newInfo) Object.assign(this.info, newInfo);
        if (this.isHidden) return;

        const context = this.context;
        context.clearRect(0, 0, this.width, this.height);
        this.drawHeader(context);
        if (this.info.hideNetwork) return;
        this.drawEdges(context);
        this.drawNodes(context);
        this.drawInputLabels(context);
        this.drawFooter(context);
    }

    drawHeader(context) {
        context.textAlign = 'left';
        context.textBaseline = 'alphabetic';
        context.fillStyle = TEXT_STRONG;
        context.font = `bold 14px ${FONT_FAMILY}`;
        context.fillText(this.title, PANEL_SIDE_PADDING, 24);

        context.fillStyle = TEXT_MUTED;
        context.font = `13px ${FONT_FAMILY}`;
        (this.info.statusText || '').split('\n').forEach((line, i) => {
            context.fillText(line, PANEL_SIDE_PADDING, 41 + 12 * i);
        });
        // column captions: "input (n)", "hidden (d)", ... (hidden entirely if neighbours would overlap)
        if (!this.info.hideNetwork) {
            const layerSizes = this.mlp.sizes;
            const lastLayer = layerSizes.length - 1;
            const captions = layerSizes.map((nodeCount, layerIndex) => {
                const name = layerIndex === 0 ? 'input' : layerIndex === lastLayer ? 'output' : 'hidden';
                return `${name} (${nodeCount})`;
            });

            const COLUMN_PADDING = 8;   // minimum gap between neighbouring captions
            context.font = `11px ${FONT_FAMILY}`;
            const widestCaption = Math.max(...captions.map(text => context.measureText(text).width));

            if (widestCaption + COLUMN_PADDING <= this.columnSpacing) {
                context.textAlign = 'center';
                context.fillStyle = TEXT_MUTED;
                captions.forEach((text, layerIndex) => {
                    context.fillText(text, this.layerX[layerIndex], PANEL_TOP_MARGIN - 8);
                });
            }
        }
    }

    drawEdges(context) {
        if (this.edgeMode === NetworkViz.EDGE_MODE_WEIGHTS) {
            // weights never change while playing, so draw once into an offscreen canvas and reuse 
            if (this.edgeCacheIsStale) {
                this.edgeCacheContext.clearRect(0, 0, this.width, this.height);
                this.drawEdgeLayers(this.edgeCacheContext, NetworkViz.EDGE_MODE_WEIGHTS);
                this.edgeCacheIsStale = false;
            }
            context.drawImage(this.edgeCacheCanvas, 0, 0, this.width, this.height);
        } else {
            this.drawEdgeLayers(context, NetworkViz.EDGE_MODE_SIGNAL);
        }
    }

    drawEdgeLayers(context, edgeMode) {
        const showSignal = edgeMode === NetworkViz.EDGE_MODE_SIGNAL;

        for (let layer = 0; layer < this.layerCount; layer++) {
            const inputCount = this.mlp.sizes[layer];
            const outputCount = this.mlp.sizes[layer + 1];
            const layerWeights = this.weights[layer];
            const layerInputs = showSignal ? (this.activations[layer] || this.zeroVector(inputCount)) : null;

            // what an edge's value is, and the largest such value in this layer to normalise strength
            const edgeValue = (outputIndex, inputIndex) => showSignal
                ? layerWeights[outputIndex * inputCount + inputIndex] * layerInputs[inputIndex]
                : layerWeights[outputIndex * inputCount + inputIndex];

            let strongestEdgeValue = this.largestWeightPerLayer[layer];
            if (showSignal) {
                strongestEdgeValue = 1e-9;
                for (let outputIndex = 0; outputIndex < outputCount; outputIndex++) {
                    for (let inputIndex = 0; inputIndex < inputCount; inputIndex++) {
                        strongestEdgeValue = Math.max(strongestEdgeValue, Math.abs(edgeValue(outputIndex, inputIndex)));
                    }
                }
            }

            // group edges into (strength level x sign) so a layer needs only 16 strokes
            const bucketPaths = new Array(EDGE_STRENGTH_LEVELS * 2).fill(null);
            const sourceX = this.layerX[layer];
            const targetX = this.layerX[layer + 1];
            const sourceYPositions = this.nodeY[layer];
            const targetYPositions = this.nodeY[layer + 1];

            for (let outputIndex = 0; outputIndex < outputCount; outputIndex++) {
                for (let inputIndex = 0; inputIndex < inputCount; inputIndex++) {
                    const value = edgeValue(outputIndex, inputIndex);
                    const relativeStrength = Math.abs(value) / strongestEdgeValue;
                    if (relativeStrength < MIN_VISIBLE_EDGE_STRENGTH) continue;

                    const strengthLevel = Math.min(
                        EDGE_STRENGTH_LEVELS - 1,
                        Math.floor(Math.pow(relativeStrength, 0.7) * EDGE_STRENGTH_LEVELS)
                    );
                    const bucketIndex = strengthLevel * 2 + (value > 0 ? 1 : 0);
                    if (!bucketPaths[bucketIndex]) bucketPaths[bucketIndex] = new Path2D();
                    bucketPaths[bucketIndex].moveTo(sourceX, sourceYPositions[inputIndex]);
                    bucketPaths[bucketIndex].lineTo(targetX, targetYPositions[outputIndex]);
                }
            }

            // weakest first, so the strongest edges end up on top.
            for (let bucketIndex = 0; bucketIndex < bucketPaths.length; bucketIndex++) {
                if (!bucketPaths[bucketIndex]) continue;
                const strengthLevel = bucketIndex >> 1;
                const isPositive = (bucketIndex & 1) === 1;
                const alpha = (0.05 + 0.0857 * strengthLevel).toFixed(2);
                context.strokeStyle = rgbaString(isPositive ? COLOR_POSITIVE_WEIGHT : COLOR_NEGATIVE_WEIGHT, alpha);
                context.lineWidth = 0.4 + 0.17 * strengthLevel;
                context.stroke(bucketPaths[bucketIndex]);
            }
        }
    }

    drawNodes(context) {
        const outputLayerIndex = this.layerCount;
        context.textBaseline = 'middle';

        for (let layerIndex = 0; layerIndex <= outputLayerIndex; layerIndex++) {
            const nodeCount = this.mlp.sizes[layerIndex];
            const layerActivations = this.activations[layerIndex];
            const isOutputLayer = layerIndex === outputLayerIndex;
            const columnX = this.layerX[layerIndex];
            const radius = this.nodeRadiusPerLayer[layerIndex];

            const showsProbabilities = isOutputLayer && this.outputKind === 'softmax' && layerActivations;
            if (showsProbabilities) softmaxInto(layerActivations, this.outputProbabilities);

            for (let nodeIndex = 0; nodeIndex < nodeCount; nodeIndex++) {
                const nodeY = this.nodeY[layerIndex][nodeIndex];

                let displayedValue = 0;
                if (layerActivations) {
                    if (!isOutputLayer) displayedValue = layerActivations[nodeIndex];
                    else if (showsProbabilities) displayedValue = this.outputProbabilities[nodeIndex];
                    else displayedValue = Math.tanh(layerActivations[nodeIndex] / this.valueScale);
                }

                // backing keeps edges from cluttering the node; the activation color is drawn over it.
                context.beginPath();
                context.arc(columnX, nodeY, radius, 0, Math.PI * 2);
                context.fillStyle = rgbaString(COLOR_NODE_BACKING, 0.55);
                context.fill();
                context.fillStyle = activationFillStyle(displayedValue);
                context.fill();

                // ring: the bias (inputs have none, so they get a faint neutral ring)
                if (layerIndex > 0) {
                    const bias = this.biases[layerIndex - 1][nodeIndex];
                    context.lineWidth = 0.5 + 2.2 * Math.min(1, Math.abs(bias) / this.largestBias);
                    context.strokeStyle = rgbaString(bias >= 0 ? COLOR_POSITIVE_WEIGHT : COLOR_NEGATIVE_WEIGHT, 0.95);
                } else {
                    context.lineWidth = 0.6;
                    context.strokeStyle = 'rgba(255,255,255,0.45)';
                }
                context.stroke();

                if (isOutputLayer) this.drawOutputNodeDecoration(context, nodeIndex, columnX, nodeY, radius, layerActivations);
            }
        }
    }

    drawOutputNodeDecoration(context, nodeIndex, columnX, nodeY, radius, layerActivations) {
        const isChosenAction = this.outputKind === 'softmax' && nodeIndex === this.info.chosenAction;
        if (isChosenAction) {
            context.beginPath();
            context.arc(columnX, nodeY, radius + 4, 0, Math.PI * 2);
            context.lineWidth = this.info.chosenColor ? 3.5 : 2.5;
            context.strokeStyle = this.info.chosenColor || TEXT_STRONG;
            context.stroke();
        }

        let labelText;
        if (this.outputKind === 'softmax') {
            const percentage = layerActivations ? (this.outputProbabilities[nodeIndex] * 100).toFixed(0) : 0;
            labelText = `${this.outputLabels[nodeIndex] || nodeIndex} ${percentage}%`;
            if (this.info.blocked && this.info.blocked[nodeIndex]) labelText += ' \u2715';
        } else {
            labelText = `V(s) = ${layerActivations ? layerActivations[nodeIndex].toFixed(2) : '0.00'}`;
        }

        context.textAlign = 'left';
        context.fillStyle = isChosenAction ? TEXT_STRONG : TEXT_NORMAL;
        context.font = `${isChosenAction ? 'bold ' : ''}11px ${FONT_FAMILY}`;
        context.fillText(labelText, columnX + radius + 8, nodeY);
    }

    /** group titles above each block of inputs, and a label beside every input node */
    drawInputLabels(context) {
        if (this.inputGroups.length === 0) return;
        context.textBaseline = 'middle';
        
        context.textAlign = 'right';
        const titleFontSize = Math.min(10, this.inputSpacing * 0.98);
        context.font = `bold ${titleFontSize}px ${FONT_FAMILY}`;
        context.fillStyle = TEXT_STRONG;
        const labelRightEdge = this.layerX[0] - this.nodeRadiusPerLayer[0] - 6;
        this.inputGroups.forEach((group, groupIndex) => {
            context.fillText(group.title.toUpperCase(), labelRightEdge, this.groupTitleY[groupIndex]);
        });

        if (this.inputSpacing < MIN_READABLE_LABEL_SPACING) return;
        context.textAlign = 'right';
        context.font = `${Math.min(INPUT_LABEL_FONT_SIZE, this.inputSpacing * 0.95)}px ${FONT_FAMILY}`;
        context.fillStyle = TEXT_NORMAL;
        
        for (const group of this.inputGroups) {
            for (const item of group.items) {
                context.fillText(item.label, labelRightEdge, this.nodeY[0][item.inputIndex]);
            }
        }
    }

    drawFooter(context) {
        context.textAlign = 'left';
        context.textBaseline = 'alphabetic';
        context.font = `12px ${FONT_FAMILY}`;
        const colorText = color => `rgb(${color[0]},${color[1]},${color[2]})`;

        // small example nodes for the legend: filled = strongly activated node | ring = empty node with only a bias ring
        const SWATCH_RADIUS = 4;
        const filledSwatch = color => ({ swatch: 'filled', color });
        const ringSwatch = color => ({ swatch: 'ring', color });

        // an item is either [text, color] or a swatch object
        const drawLine = (items, baselineY) => {
            let cursorX = PANEL_SIDE_PADDING;
            const swatchCenterY = baselineY - 3.5;
            for (const item of items) {
                if (Array.isArray(item)) {
                    const [text, color] = item;
                    context.fillStyle = color;
                    context.fillText(text, cursorX, baselineY);
                    cursorX += context.measureText(text).width + 4;
                    continue;
                }
                context.beginPath();
                context.arc(cursorX + SWATCH_RADIUS, swatchCenterY, SWATCH_RADIUS, 0, Math.PI * 2);
                context.fillStyle = rgbaString(COLOR_NODE_BACKING, 0.55);   // same backing as real nodes
                context.fill();
                if (item.swatch === 'filled') {
                    context.fillStyle = rgbaString(item.color, 1);
                    context.fill();
                    context.lineWidth = 0.6;
                    context.strokeStyle = 'rgba(255,255,255,0.45)';
                } else {
                    context.lineWidth = 1.8;
                    context.strokeStyle = rgbaString(item.color, 0.95);
                }
                context.stroke();
                cursorX += SWATCH_RADIUS * 2 + 4;
            }
        };

        const edgeMeaning = this.edgeMode === NetworkViz.EDGE_MODE_SIGNAL ? '= weight \u00d7 input' : '= weight';
        drawLine([
            ['edges', TEXT_MUTED],
            ['pink +ve', colorText(COLOR_POSITIVE_WEIGHT)], ['blue \u2212ve', colorText(COLOR_NEGATIVE_WEIGHT)],
            [edgeMeaning, TEXT_MUTED],
            ['|  click to switch view']
        ], this.height - 40);
        drawLine([
            ['nodes', TEXT_MUTED],
            filledSwatch(COLOR_POSITIVE_ACTIVATION), ['+ve', colorText(COLOR_POSITIVE_ACTIVATION)],
            filledSwatch(COLOR_NEGATIVE_ACTIVATION), ['\u2212ve', colorText(COLOR_NEGATIVE_ACTIVATION)],
            ['= activation (clear = 0)', TEXT_MUTED]
        ], this.height - 26);
        drawLine([
            ['ring', TEXT_MUTED],
            ringSwatch(COLOR_POSITIVE_WEIGHT), ['+ve', colorText(COLOR_POSITIVE_WEIGHT)],
            ringSwatch(COLOR_NEGATIVE_WEIGHT), ['\u2212ve', colorText(COLOR_NEGATIVE_WEIGHT)],
            ['=bias', TEXT_MUTED]
        ], this.height - 12);
        if (this.ringLegend.length) {
            const items = [['decision', TEXT_MUTED]];
            for (const [text, hex] of this.ringLegend) {
                const rgb = hexToRgb(hex);
                items.push(ringSwatch(rgb), [text, colorText(rgb)]);
            }
            items.push(['\u00b7 \u2715 = blocked move', TEXT_MUTED]);
            drawLine(items, this.height - 54);
        }
    }
}

NetworkViz.EDGE_MODE_SIGNAL = 'signal';
NetworkViz.EDGE_MODE_WEIGHTS = 'weights';
NetworkViz.instances = [];
