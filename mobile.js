/* mobile layout = vertical networks + swipe controls. load after nn_viz.js, should be before snake.js */
(() => {
    const MOBILE_QUERY = window.matchMedia('(max-width: 900px)');
    const proto = NetworkViz.prototype;
    const original = { ...Object.fromEntries(
        ['computeLayout', 'drawHeader', 'drawEdgeLayers', 'drawNodes', 'drawOutputNodeDecoration', 'drawInputLabels', 'drawFooter']
            .map(name => [name, proto[name]])) };

    // in vertical mode layerX holds each layer's HEIGHT and nodeY holds each node's SIDEWAYS position
    // so swapping x and y while drawing reuses the desktop edge and node code
    const swapAxes = context => context.transform(0, 1, 1, 0, 0, 0);

    // actor flows downwards, the critic (value output) flows upwards, so some phones can see the tail end of critic below game
    ///mine is too smol T_T
    const flowsUp = viz => viz.outputKind === 'value';

    proto.computeLayout = function () {
        if (!MOBILE_QUERY.matches) return original.computeLayout.call(this);

        const sizes = this.mlp.sizes;
        const last = sizes.length - 1;
        const usableWidth = this.width - 20;
        const inputDepth = 150;
        const outputDepth = flowsUp(this) ? 80 : this.height - 40;
        const start = flowsUp(this) ? this.height - inputDepth : inputDepth;
        this.layerX = sizes.map((_, i) => start + (outputDepth - start) * i / last);

        const GAP = 0.8;   // space between input groups, in node spacings
        const slots = sizes[0] + Math.max(0, this.inputGroups.length - 1) * GAP;
        this.inputSpacing = usableWidth / slots;

        this.nodeY = sizes.map((count, layer) => {
            const positions = new Float32Array(count);
            if (layer === 0 && this.inputGroups.length) {
                let cursor = 10;
                for (const group of this.inputGroups) {
                    for (const item of group.items) {
                        positions[item.inputIndex] = cursor + this.inputSpacing / 2;
                        cursor += this.inputSpacing;
                    }
                    cursor += GAP * this.inputSpacing;
                }
            } else {
                for (let i = 0; i < count; i++) positions[i] = 10 + usableWidth * (i + 0.5) / count;
            }
            return positions;
        });

        const radius = Math.max(1.8, Math.min(6, usableWidth / Math.max(...sizes.slice(1, last)) * 0.42));
        this.nodeRadiusPerLayer = sizes.map((_, i) => i === last ? 13 : radius);
    };

    proto.drawHeader = function (context) {
        if (!MOBILE_QUERY.matches) return original.drawHeader.call(this, context);
        const { hideNetwork, statusText } = this.info;
        this.info.hideNetwork = true;           // no column captions
        if (flowsUp(this)) this.info.statusText = '';   // critic shows its title only
        original.drawHeader.call(this, context);
        Object.assign(this.info, { hideNetwork, statusText });
    };

    for (const name of ['drawEdgeLayers', 'drawNodes']) {
        proto[name] = function (context, ...rest) {
            if (!MOBILE_QUERY.matches) return original[name].call(this, context, ...rest);
            context.save();
            swapAxes(context);
            original[name].call(this, context, ...rest);
            context.restore();
        };
    }

    proto.drawOutputNodeDecoration = function (context, index, depth, across, radius, activations) {
        if (!MOBILE_QUERY.matches) return original.drawOutputNodeDecoration.apply(this, arguments);
        context.save();
        swapAxes(context);   // undo the swap so the text isn't mirrored

        const isSoftmax = this.outputKind === 'softmax';
        const chosen = isSoftmax && index === this.info.chosenAction;
        if (chosen) {
            context.beginPath();
            context.arc(across, depth, radius + 4, 0, Math.PI * 2);
            context.lineWidth = this.info.chosenColor ? 3.5 : 2.5;
            context.strokeStyle = this.info.chosenColor || TEXT_STRONG;
            context.stroke();
        }

        let text;
        if (isSoftmax) {
            const percent = activations ? (this.outputProbabilities[index] * 100).toFixed(0) : 0;
            text = `${this.outputLabels[index] || index} ${percent}%`;
            if (this.info.blocked && this.info.blocked[index]) text += ' \u2715';
        } else {
            text = `V(s) = ${activations ? activations[index].toFixed(2) : '0.00'}`;
        }
        context.textAlign = 'center';
        context.fillStyle = chosen ? TEXT_STRONG : TEXT_NORMAL;
        context.font = `${chosen ? 'bold ' : ''}11px ${FONT_FAMILY}`;
        context.fillText(text, across, depth + (flowsUp(this) ? -1 : 1) * (radius + 14));
        context.restore();
    };

    // 43 node labels dont fit across a phone, only the group names are shown
    // sideways, on up to two lines each, and nudged apart where groups are narrow
    proto.drawInputLabels = function (context) {
        if (!MOBILE_QUERY.matches) return original.drawInputLabels.call(this, context);
        const up = flowsUp(this);
        const away = up ? 1 : -1;   // below the critic inputs, above the actor
        const inputsY = this.layerX[0];
        const LINE = 10;
        context.font = `bold 9.5px ${FONT_FAMILY}`;
        context.textBaseline = 'middle';
        context.textAlign = 'left';

        const labels = this.inputGroups.map(group => {
            const centre = group.items.reduce((sum, item) => sum + this.nodeY[0][item.inputIndex], 0) / group.items.length;
            const [first, ...rest] = group.title.split(' ');
            const lines = rest.length ? [first, rest.join(' ')] : [first];
            const lift = group.title === 'Snake length' ? 50 : 0;
            return { centre, x: centre, lines, lift, half: lines.length * LINE / 2 };
        });
        // push overlapping labels right, then pull back any that left the panel
        let edge = 1;
        const level = labels.filter(label => !label.lift);   // raised labels need no sideways room
        for (const label of level) {
            label.x = Math.max(label.x, edge + label.half);
            edge = label.x + label.half + 1;
        }
        edge = this.width - 1;
        for (const label of [...level].reverse()) {
            label.x = Math.min(label.x, edge - label.half);
            edge = label.x - label.half - 1;
        }

        context.strokeStyle = 'rgba(255,255,255,0.45)';
        context.lineWidth = 0.6;
        context.fillStyle = TEXT_STRONG;
        for (const label of labels) {
            context.beginPath();
            context.moveTo(label.centre, inputsY + away * 5);
            context.lineTo(label.x, inputsY + away * (15 + label.lift));
            context.stroke();

            // critic labels hang below the nodes, so start them one label-length further down
            const length = up ? Math.max(...label.lines.map(line => context.measureText(line).width)) : 0;
            label.lines.forEach((line, i) => {
                context.save();
                context.translate(label.x + (i - (label.lines.length - 1) / 2) * LINE, inputsY + away * (17 + label.lift) + length);
                context.rotate(-Math.PI / 2);
                context.fillText(line, 0, 0);
                context.restore();
            });
        }
    };

    proto.drawFooter = function (context) {
        if (!MOBILE_QUERY.matches) return original.drawFooter.call(this, context);
        if (!flowsUp(this)) return;   // the actor has no legend on mobile
        const scale = Math.min(1, this.width / 430);   // shrink the legend on narrow screens
        context.save();
        context.translate(0, this.height);
        context.scale(scale, scale);
        context.translate(0, -this.height);
        original.drawFooter.call(this, context);
        context.restore();
    };

    // ---- swipe controls (the keypad is hidden on mobile) ----
    const screen = document.getElementById('snakegame');
    let from = null;
    screen.addEventListener('touchstart', e => { from = e.touches[0]; }, { passive: true });
    screen.addEventListener('touchmove', e => {
        if (!from) return;
        e.preventDefault();
        const to = e.touches[0];
        const dx = to.clientX - from.clientX, dy = to.clientY - from.clientY;
        if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
        const name = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 'RIGHT' : 'LEFT') : (dy > 0 ? 'DOWN' : 'UP');
        requestDirection(DIRECTIONS[name]);   // from snake.js
        from = to;
    }, { passive: false });

    // starting a game reveals the actor panel above, so bring the screen back into view
    screen.addEventListener('click', () => {
        if (!MOBILE_QUERY.matches || !document.body.classList.contains('title-screen')) return;
        setTimeout(() => {
            if (!document.body.classList.contains('title-screen')) screen.scrollIntoView({ block: 'center' });
        }, 50);
    });
})();
