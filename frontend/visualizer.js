// Reactive multi-ribbon wave visualizer and Antigravity-style interactive hero particle field.
export function makeVisualizer(canvas) {
  const ctx = canvas?.getContext("2d");
  if (!ctx) return { setMode() {}, setLevel() {} };

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let frame = 0;
  let mode = "idle";
  let inView = true;
  let phase = 0;
  let targetLevel = 0;
  let smoothedLevel = 0;
  let last = 0;

  const stops = ["#3564c8", "#5189dc", "#608de4", "#8ab6ed"];
  const speeds = { idle: 0.007, listening: 0.055, thinking: 0.08, speaking: 0.065 };

  function draw() {
    const { width: w, height: h } = canvas.getBoundingClientRect();
    if (!w || !h) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, stops[0]);
    grad.addColorStop(0.35, stops[1]);
    grad.addColorStop(0.7, stops[2]);
    grad.addColorStop(1, stops[3]);

    const energy =
      mode === "listening"
        ? 0.25 + Math.min(1, smoothedLevel * 5.2) * 0.85
        : mode === "speaking"
          ? 0.52 + Math.sin(phase * 1.9) * 0.14
          : mode === "thinking"
            ? 0.34
            : 0.31;

    const layers = 26;
    for (let layer = 0; layer < layers; layer++) {
      const s = layer / (layers - 1) - 0.5;
      ctx.strokeStyle = grad;
      ctx.lineWidth = layer % 5 === 0 ? 1.4 : 0.8;
      ctx.globalAlpha = (mode === "idle" ? 0.34 : 0.44) * (1 - Math.abs(s) * 1.3);
      ctx.beginPath();
      const steps = 110;
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const env = Math.pow(Math.sin(Math.PI * t), 1.35);
        const wave =
          Math.sin(t * 9.5 + phase + s * 2.2) * 0.3 + Math.cos(t * 15.2 - phase * 1.25 + s * 1.5) * 0.15;
        const y = h * 0.5 + wave * h * 0.44 * energy * env + s * h * 0.12 * env;
        const x = t * w;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  const shouldAnimate = () => !reduced.matches && !document.hidden && inView;

  function tick(now) {
    if (!shouldAnimate()) {
      frame = 0;
      return;
    }
    if (now - last > 28) {
      phase += (speeds[mode] ?? speeds.idle) + smoothedLevel * 0.12;
      smoothedLevel += (targetLevel - smoothedLevel) * 0.28;
      draw();
      last = now;
    }
    frame = requestAnimationFrame(tick);
  }

  function update() {
    cancelAnimationFrame(frame);
    draw();
    frame = shouldAnimate() ? requestAnimationFrame(tick) : 0;
  }

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      inView = Boolean(entry?.isIntersecting);
      update();
    }).observe(canvas);
  }

  new ResizeObserver(draw).observe(canvas);
  reduced.addEventListener("change", update);
  document.addEventListener("visibilitychange", update);
  draw();

  return {
    setMode(nextMode) {
      mode = nextMode || "idle";
      if (mode !== "listening") {
        targetLevel = 0;
        smoothedLevel = 0;
      }
      update();
    },
    setLevel(level) {
      targetLevel = Math.max(0, Math.min(1, level || 0));
    },
  };
}

export function makeHeroField(canvas, container) {
  const ctx = canvas?.getContext("2d");
  if (!ctx || !container) return { setMode() {}, setLevel() {} };

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const palette = ["#719389", "#94b2a3", "#80a394", "#779e91", "#a8bdb3"];
  const pointer = { x: -9999, y: -9999, vx: 0, vy: 0, active: false, smoothX: 0, smoothY: 0 };

  let width = 0;
  let height = 0;
  let particles = [];
  let pulses = [];
  let frame = 0;
  let mode = "idle";
  let inView = true;
  let targetLevel = 0;
  let smoothedLevel = 0;
  let clock = 0;

  function buildParticles() {
    const rect = container.getBoundingClientRect();
    width = rect.width;
    height = rect.height;
    if (!width || !height) return;

    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const spacing = Math.max(46, Math.min(64, Math.round(Math.sqrt((width * height) / 220))));
    const cols = Math.ceil(width / spacing) + 1;
    const rows = Math.ceil(height / spacing) + 1;
    const offsetX = (width - (cols - 1) * spacing) * 0.5;
    const offsetY = (height - (rows - 1) * spacing) * 0.5;

    particles = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const seed = Math.sin((r + 1) * 12.9898 + (c + 1) * 78.233) * 43758.5453;
        const randA = seed - Math.floor(seed);
        const randB = seed * 1.73 - Math.floor(seed * 1.73);
        const homeX = offsetX + c * spacing + (randA - 0.5) * spacing * 0.55;
        const homeY = offsetY + r * spacing + (randB - 0.5) * spacing * 0.55;
        particles.push({
          homeX,
          homeY,
          x: homeX,
          y: homeY,
          vx: 0,
          vy: 0,
          phase: randA * Math.PI * 2,
          driftRadius: 3 + randB * 5.5,
          length: 4.5 + randA * 6.5,
          thickness: 1.35 + randB * 0.9,
          baseAngle: (randA - 0.5) * Math.PI,
          angle: (randA - 0.5) * Math.PI,
          color: palette[(r * 3 + c) % palette.length],
          baseAlpha: 0.16 + randB * 0.18,
          isDot: randA > 0.78,
        });
      }
    }
  }

  function step(now = performance.now()) {
    if (!width || !height) return;
    clock += mode === "idle" ? 0.025 : 0.038;
    smoothedLevel += (targetLevel - smoothedLevel) * 0.22;

    if (pointer.active) {
      pointer.smoothX += (pointer.x - pointer.smoothX) * 0.22;
      pointer.smoothY += (pointer.y - pointer.smoothY) * 0.22;
    }
    pointer.vx *= 0.86;
    pointer.vy *= 0.86;

    ctx.clearRect(0, 0, width, height);

    if (pointer.active) {
      const aura = ctx.createRadialGradient(
        pointer.smoothX,
        pointer.smoothY,
        0,
        pointer.smoothX,
        pointer.smoothY,
        210,
      );
      aura.addColorStop(0, "rgba(99, 149, 128, 0.14)");
      aura.addColorStop(0.55, "rgba(146, 185, 167, 0.065)");
      aura.addColorStop(1, "rgba(146, 185, 167, 0)");
      ctx.fillStyle = aura;
      ctx.fillRect(0, 0, width, height);
    }

    // A diffused highlight replaces the hard stroke at the front of each ripple.
    for (let i = pulses.length - 1; i >= 0; i--) {
      const pulse = pulses[i];
      const progress = Math.max(0, Math.min(1, (now - pulse.startedAt) / 720));
      if (progress >= 1) {
        pulses.splice(i, 1);
        continue;
      }
      pulse.r = 20 + 160 * (1 - (1 - progress) ** 2);
      pulse.alpha = (1 - Math.exp(-progress * 12)) * (1 - progress) ** 1.8;
      const spread = 24;
      const halo = ctx.createRadialGradient(pulse.x, pulse.y, 0, pulse.x, pulse.y, pulse.r + spread);
      halo.addColorStop(Math.max(0, (pulse.r - spread) / (pulse.r + spread)), "rgba(87, 141, 119, 0)");
      halo.addColorStop(pulse.r / (pulse.r + spread), `rgba(87, 141, 119, ${pulse.alpha * 0.19})`);
      halo.addColorStop(1, "rgba(87, 141, 119, 0)");
      ctx.fillStyle = halo;
      ctx.fillRect(
        pulse.x - pulse.r - spread,
        pulse.y - pulse.r - spread,
        (pulse.r + spread) * 2,
        (pulse.r + spread) * 2,
      );
    }

    const orbX = width * 0.5;
    const orbY = height * 0.24;
    const voiceEnergy =
      mode === "listening"
        ? Math.min(1, smoothedLevel * 5.2)
        : mode === "speaking"
          ? 0.32 + Math.sin(clock * 2.2) * 0.12
          : mode === "thinking"
            ? 0.24
            : 0;
    const radius = 185;

    for (const p of particles) {
      const floatX = Math.cos(clock + p.phase) * p.driftRadius;
      const floatY = Math.sin(clock * 0.85 + p.phase) * p.driftRadius;
      let targetX = p.homeX + floatX;
      let targetY = p.homeY + floatY;
      let targetAngle = p.baseAngle + Math.sin(clock * 0.7 + p.phase) * 0.22;
      let boost = 0;

      // Keep center directly behind headline/orb calm and subtly breathe with voice energy.
      const odx = p.homeX - orbX;
      const ody = p.homeY - orbY;
      const oDist = Math.hypot(odx, ody) || 1;
      if (voiceEnergy > 0.01 && oDist < 340) {
        const ripple = Math.sin(oDist * 0.045 - clock * 4.5) * voiceEnergy * 10 * (1 - oDist / 340);
        targetX += (odx / oDist) * ripple;
        targetY += (ody / oDist) * ripple;
        boost = Math.max(boost, voiceEnergy * 0.38 * (1 - oDist / 340));
      }

      if (pointer.active) {
        const dx = p.x - pointer.smoothX;
        const dy = p.y - pointer.smoothY;
        const dist = Math.hypot(dx, dy);
        if (dist < radius && dist > 0.001) {
          const force = Math.pow(1 - dist / radius, 1.45);
          const push = force * 34;
          const swirlX = (-dy / dist) * force * 8;
          const swirlY = (dx / dist) * force * 8;
          targetX += (dx / dist) * push + swirlX + pointer.vx * force * 0.45;
          targetY += (dy / dist) * push + swirlY + pointer.vy * force * 0.45;
          targetAngle = Math.atan2(dy, dx);
          boost = Math.max(boost, force * 0.75);
        }
      }

      for (const pulse of pulses) {
        const pdx = p.homeX - pulse.x;
        const pdy = p.homeY - pulse.y;
        const pDist = Math.hypot(pdx, pdy) || 1;
        const band = Math.abs(pDist - pulse.r);
        if (band < 48) {
          const wave = (1 - band / 48) * pulse.alpha * 22;
          targetX += (pdx / pDist) * wave;
          targetY += (pdy / pDist) * wave;
          boost = Math.max(boost, (1 - band / 48) * pulse.alpha * 0.65);
        }
      }

      // Spring-damper integration for fluid Antigravity return.
      p.vx = (p.vx + (targetX - p.x) * 0.095) * 0.78;
      p.vy = (p.vy + (targetY - p.y) * 0.095) * 0.78;
      p.x += p.vx;
      p.y += p.vy;

      const angleDiff = Math.atan2(Math.sin(targetAngle - p.angle), Math.cos(targetAngle - p.angle));
      p.angle += angleDiff * 0.16;

      // Gently fade particles in the tight inner halo directly behind the text/orb for crisp readability.
      const centerClear = Math.min(1, Math.max(0.28, (oDist - 55) / 170));
      const alpha = Math.min(0.82, (p.baseAlpha + boost * 0.52) * centerClear);

      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(p.angle);
      ctx.globalAlpha = alpha;
      ctx.fillStyle = p.color;
      if (p.isDot) {
        const r = p.thickness * (0.95 + boost * 0.55);
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const len = p.length * (1 + boost * 0.75);
        const th = p.thickness * (1 + boost * 0.25);
        ctx.beginPath();
        ctx.roundRect(-len * 0.5, -th * 0.5, len, th, th * 0.5);
        ctx.fill();
      }
      ctx.restore();
    }
    ctx.globalAlpha = 1;
  }

  let lastFrame = 0;

  function loop(now) {
    if (reduced.matches || document.hidden || !inView) {
      frame = 0;
      return;
    }
    if (now - lastFrame >= (pulses.length ? 8 : 32)) {
      step(now);
      lastFrame = now;
    }
    frame = requestAnimationFrame(loop);
  }

  function syncState() {
    cancelAnimationFrame(frame);
    if (reduced.matches) {
      step();
      return;
    }
    if (!document.hidden && inView) frame = requestAnimationFrame(loop);
  }

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      inView = Boolean(entry?.isIntersecting);
      syncState();
    }).observe(container);
  }

  container.addEventListener("pointermove", (event) => {
    if (reduced.matches || event.pointerType === "touch") return;
    const rect = container.getBoundingClientRect();
    const nx = event.clientX - rect.left;
    const ny = event.clientY - rect.top;
    if (!pointer.active) {
      pointer.smoothX = nx;
      pointer.smoothY = ny;
    } else {
      pointer.vx = Math.max(-24, Math.min(24, nx - pointer.x));
      pointer.vy = Math.max(-24, Math.min(24, ny - pointer.y));
    }
    pointer.x = nx;
    pointer.y = ny;
    pointer.active = true;
  });

  container.addEventListener("pointerleave", () => {
    pointer.active = false;
  });

  container.addEventListener("pointerdown", (event) => {
    if (reduced.matches) return;
    const rect = container.getBoundingClientRect();
    if (pulses.length >= 4) pulses.shift();
    pulses.push({
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
      startedAt: performance.now(),
      r: 20,
      alpha: 0,
    });
  });

  new ResizeObserver(() => {
    buildParticles();
    if (reduced.matches) step();
  }).observe(container);

  reduced.addEventListener("change", syncState);
  document.addEventListener("visibilitychange", syncState);

  buildParticles();
  syncState();

  return {
    setMode(nextMode) {
      mode = nextMode || "idle";
      if (mode !== "listening") {
        targetLevel = 0;
        smoothedLevel = 0;
      }
    },
    setLevel(level) {
      targetLevel = Math.max(0, Math.min(1, level || 0));
    },
  };
}
