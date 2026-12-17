(() => {
  "use strict";
  function diagramArt() {
    const cube = (x, y, s, tone = "blue", extra = "") =>
      `<use href="#dyn-${tone}" transform="translate(${x} ${y}) scale(${s})" ${extra}/>`;
    const block = (
      id,
      top,
      left,
      right,
    ) => `<g id="dyn-${id}" stroke="#203847" stroke-width="2.5" stroke-linejoin="round">
    <path d="M0-38 36-20 0-2-36-20Z" fill="${top}"/><path d="M-36-20 0-2V39L-36 20Z" fill="${left}"/>
    <path d="M36-20 0-2V39L36 20Z" fill="${right}"/></g>`;
    const spark = (x, y, r, color) =>
      `<path d="M0-9Q1-1 8 0Q1 1 0 9Q-1 1-8 0Q-1-1 0-9" transform="translate(${x} ${y}) scale(${r})" fill="${color}"/>`;
    const defs = `<defs>
    ${block("blue", "#d8f6f6", "#96d4dd", "#58a5b8")}${block("gold", "#ffebbe", "#ffc580", "#e89155")}${block("both", "#fbefcd", "#f7b372", "#71bdcb")}
  </defs>`;
    const label = (x, y, str, color = "#254456", size = 15) =>
      `<text x="${x}" y="${y}" text-anchor="middle" fill="${color}" font-weight="650" font-size="${size}">${str}</text>`;
    const blue = "#216075",
      gold = "#89502d";
    const blueTrail = `<path d="M305 157Q337 64 403 83" fill="none" stroke="#4b8898" stroke-dasharray="5 6" stroke-width="2.3"/>
    <g id="dyn-ghosts">${cube(315, 137, 0.52, "blue", 'opacity=".19"')}${cube(346, 99, 0.6, "blue", 'opacity=".33"')}</g>`;
    const scenes = [
      `<g class="dyn-scene">
      <path d="M202 157 249 135 295 157 249 180Z" fill="#edbd88" fill-opacity=".18" stroke="#c79a6a" stroke-dasharray="4 4"/>
      <circle id="dyn-halo" cx="249" cy="126" r="49" fill="#ffd483" opacity="0"/><g id="dyn-steady">${cube(249, 126, 0.94, "gold")}</g>
      ${label(249, 205, "Static 3D", gold, 17)}
      ${blueTrail}<g id="dyn-moving">${cube(0, 0, 0.84)}</g>
      ${label(371, 205, "Dynamic 4D", blue, 17)}
      ${spark(218, 69, 0.8, "#e09445")}${spark(420, 121, 0.77, "#5795a7")}
    </g>`,
      `<g class="dyn-scene">
      <g id="dyn-beam">
        <path d="M215 149H414" stroke="#274658" stroke-width="5" stroke-linecap="round"/>
        ${cube(246, 120, 0.73, "gold")}${cube(381, 120, 0.73)}
        <path d="M338 102L350 102M329 113H348M337 124H350" stroke="#5e9cac" stroke-linecap="round" stroke-width="2.4"/>
      </g>
      <path d="M314 150 335 195H293Z" fill="#cedbd9" stroke="#274658" stroke-width="2.6" stroke-linejoin="round"/>
      <circle cx="314" cy="149" r="5" fill="#fffdf6" stroke="#274658" stroke-width="2"/>
      ${label(246, 222, "Static 3D", gold, 16)}${label(381, 222, "Dynamic 4D", blue, 16)}
    </g>`,
      `<g class="dyn-scene">
      ${[0, 1, 2, 3, 4]
        .map(
          (
            i,
          ) => `<g ${i === 4 ? 'id="dyn-late"' : ""} transform="translate(0 ${-i * 23})">
        <path d="M237 189 310 160 385 189V197L310 226 237 197Z" fill="${i === 4 ? "#eba05b" : "#b8d8dc"}" stroke="#294c60" stroke-width="1.8" stroke-linejoin="round"/>
        <path d="M237 189 310 160 385 189 310 218Z" fill="${i === 4 ? "#ffda9b" : "#e3f3f4"}" stroke="#294c60" stroke-width="1.8" stroke-linejoin="round"/>
        ${i === 4 ? [268, 289, 310, 331, 352].map((x, j) => `<circle cx="${x}" cy="${189 + (j % 2 ? -4 : 2)}" r="3.2" fill="#93552b"/>`).join("") : ""}</g>`,
        )
        .join("")}
      ${label(326, 44, "Late-layer MLPs", gold, 17)}
      <path d="M388 49Q410 57 397 83L395 73M397 83L407 78" stroke="#9f6437" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    </g>`,
      `<g class="dyn-scene">
      <path d="M213 65V197H423M215 145H422M215 96H422" fill="none" stroke="#cededb" stroke-width="1.6"/>
      <path d="M215 170L241 137 262 159 286 98 307 137 331 90 348 125 364 79 387 118 415 70" fill="none" stroke="#cf905b" stroke-width="2.8" stroke-dasharray="5 5" stroke-linejoin="round"/>
      <path opacity=".22" pathLength="1" d="M215 170C262 170 274 148 309 141S369 116 415 113" stroke="#277789" stroke-width="5" stroke-linecap="round" fill="none"/>
      <path id="dyn-smooth" pathLength="1" d="M215 170C262 170 274 148 309 141S369 116 415 113" stroke="#277789" stroke-width="5" stroke-linecap="round" fill="none"/>
      ${label(291, 48, "Online weights", gold, 16)}${label(367, 170, "D-EMA", blue, 18)}${label(318, 224, "Training steps", "#476574", 14)}
    </g>`,
      `<g class="dyn-scene">
      ${cube(238, 90, 0.56, "gold")}${cube(238, 185, 0.56)}
      ${label(238, 52, "Spatial", gold)}${label(238, 230, "Temporal", blue)}
      <g fill="none" stroke-width="3.2" stroke-linecap="round">
        <path opacity=".22" pathLength="1" d="M263 90Q286 90 307 132" stroke="#d58c49"/>
      <path id="dyn-space" pathLength="1" d="M263 90Q286 90 307 132" stroke="#d58c49"/>
        <path opacity=".22" pathLength="1" d="M263 185Q286 185 307 144" stroke="#468b9e"/>
      <path id="dyn-time" pathLength="1" d="M263 185Q286 185 307 144" stroke="#468b9e"/>
        <path d="M332 138H365L358 131M365 138L358 145" stroke="#324d58"/>
      </g>
      <g id="dyn-gate"><rect x="303" y="107" width="27" height="61" rx="9" fill="#234b5b"/>
        <path d="M309 125H324M309 138H324M309 151H324" stroke="#ebf6f3" stroke-width="1.5"/>
        <g fill="#ffda9b"><circle cx="314" cy="125" r="3"/><circle cx="320" cy="138" r="3"/><circle cx="313" cy="151" r="3"/></g>
      </g>
      ${cube(402, 138, 0.8, "both")}${label(402, 200, "SDF", blue, 17)}
    </g>`,
      `<g class="dyn-scene">
      <g id="dyn-medal">
        <path fill="#4d93a5" d="M275 141 248 200 276 192 289 215 315 158 341 215 354 192 381 200 355 141Z" stroke="#1a4354" stroke-width="2.4" stroke-linejoin="round"/>
        <circle cx="315" cy="108" r="64" fill="#ffc574" stroke="#273d44" stroke-width="2.5"/>
        <circle cx="315" cy="108" r="53" fill="#ffe6ae" stroke="#d79747" stroke-width="2"/>
        <path transform="translate(278 77) scale(.382)" fill="#203e4a" d="M23 1H33L21 69H11ZM49 1H59L47 69H37ZM5 20H61L59 30H3ZM2 41H58L56 51H0ZM82 32L126 0H158V132H197V160H82V132H124V40L82 69Z"/>
      </g>
      ${spark(230, 87, 1.25, "#5091a8")}${spark(404, 122, 1.1, "#efaa50")}${spark(388, 52, 0.74, "#5091a8")}
      ${label(315, 244, "Overall average", gold, 17)}
    </g>`,
    ];
    return { defs, scenes };
  }
  function renderAbstractBubbles() {
    const section = document.getElementById("abstract");
    const sentences = [...section.querySelectorAll("[data-scene]")];
    const { defs, scenes } = diagramArt();
    const charts = {
      reasoning: [
        0,
        "174 14 279 218",
        "A cube stays in place while a second cube moves through space.",
      ],
      balance: [
        1,
        "174 34 280 218",
        "A balance tilts between static 3D and dynamic 4D.",
      ],
      layers: [
        2,
        "170 6 284 240",
        "The late MLP layer is highlighted at the top of the stack.",
      ],
      averaging: [
        3,
        "169 9 290 241",
        "The averaged weights follow a smoother path than the online weights.",
      ],
      fusion: [
        4,
        "165 14 304 237",
        "Spatial and temporal cues pass through a shared gate.",
      ],
      score: [5, "158 6 314 258", "First overall by average score."],
    };
    if (!sentences.every((s) => charts[s.dataset.scene])) return;
    const stage = document.createElement("div");
    stage.className = "abstract-bubble";
    stage.id = "abstract-bubble";
    stage.setAttribute("role", "tooltip");
    stage.setAttribute("aria-hidden", "true");
    stage.innerHTML =
      '<svg focusable="false" aria-hidden="true">' +
      defs +
      scenes.join("") +
      "</svg>";
    document.body.append(stage);
    const svg = stage.querySelector("svg");
    const illustrations = [...stage.querySelectorAll(".dyn-scene")];
    const reduce = matchMedia("(prefers-reduced-motion: reduce)");
    const get = (id) => stage.querySelector("#dyn-" + id);
    const parts = Object.fromEntries(
      [
        "moving",
        "ghosts",
        "halo",
        "beam",
        "late",
        "smooth",
        "space",
        "time",
        "medal",
      ].map((key) => [key, get(key)]),
    );
    const gate = get("gate").querySelector("rect");
    const transform = (key, value) =>
      parts[key].setAttribute("transform", value);
    const draw = (key, length) =>
      parts[key].setAttribute("stroke-dasharray", `${length} 1`);
    function ease(time, start, end) {
      const x = Math.min(1, Math.max(0, (time - start) / (end - start)));
      return x * x * (3 - 2 * x);
    }
    function pose(name, t) {
      const ramp = (a, b) => ease(t, a, b);
      const pulse = (a, b) => Math.sin(Math.PI * ramp(a, b));
      switch (name) {
        case "reasoning": {
          const u = 0.96 - 0.76 * pulse(0.1, 2.05);
          transform(
            "moving",
            `translate(${305 + 106 * u - 8 * u * u} ${157 - 186 * u + 112 * u * u})`,
          );
          parts.ghosts.style.opacity = ease(u, 0.63, 0.9);
          parts.halo.style.opacity = 0.5 * pulse(0, 1.1);
          break;
        }
        case "balance": {
          const tilt =
            14 * ramp(0, 0.62) - 28 * ramp(0.66, 1.55) + 14 * ramp(1.68, 2.34);
          transform("beam", `rotate(${tilt} 314 149)`);
          break;
        }
        case "layers": {
          const lift = 15 * ramp(0.08, 0.82) - 5 * ramp(1.25, 2.08);
          transform("late", `translate(0 ${-92 - lift})`);
          break;
        }
        case "averaging": {
          const amount = ramp(0.04, 1.68);
          draw("smooth", amount);
          break;
        }
        case "fusion":
          draw("space", ramp(0.05, 0.82));
          draw("time", ramp(0.5, 1.36));
          gate.setAttribute("fill", t < 1.28 ? "#234b5b" : "#a06030");
          break;
        case "score": {
          const scale = 0.74 + 0.3 * ramp(0.01, 0.54) - 0.04 * ramp(0.54, 0.92);
          transform(
            "medal",
            `translate(315 120) scale(${scale}) translate(-315 -120)`,
          );
          break;
        }
      }
    }

    let current = null,
      animation = 0,
      leaveTimer = 0;
    const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

    function place(sentence, point) {
      // Select the closest line, then attach the tip to an actual fragment of that sentence.
      const lines = [...sentence.getClientRects()].filter((r) => r.width > 0);
      const target =
        (point &&
          lines.find(
            (r) =>
              point.y >= r.top &&
              point.y <= r.bottom &&
              point.x >= r.left &&
              point.x <= r.right,
          )) ||
        lines.reduce((a, b) => (a.width > b.width ? a : b));
      const x = point
        ? clamp(point.x, target.left, target.right)
        : (target.left + target.right) / 2;
      const pageWidth = document.documentElement.clientWidth,
        pageHeight = document.documentElement.clientHeight;
      const w = stage.offsetWidth,
        h = stage.offsetHeight,
        inset = 12,
        gap = 18;
      const first = section.querySelector("p").getBoundingClientRect();
      const last = section
        .querySelector("p:last-of-type")
        .getBoundingClientRect();

      // Prefer a free edge of the abstract without covering the highlighted text.
      function candidate(up) {
        const near = lines.filter(
          (line) => line.left < x + w / 2 + gap && line.right > x - w / 2 - gap,
        );
        const edge = up ? near[0] : near[near.length - 1];
        const tip = clamp(x, edge.left + 4, edge.right - 4);
        const y = up ? edge.top - gap - h : edge.bottom + gap;
        const overflow = Math.max(0, inset - y, y + h + inset - pageHeight);
        const covered = Math.max(
          0,
          Math.min(last.bottom, y + h) - Math.max(first.top, y),
        );
        return {
          tip,
          y,
          side: up ? "above" : "below",
          cost: overflow * 50 + covered + Math.abs(x - tip) * 0.7,
        };
      }
      const above = candidate(true),
        below = candidate(false);
      const best = above.cost <= below.cost ? above : below;
      const left = clamp(best.tip - w / 2, inset, pageWidth - w - inset);
      stage.dataset.side = best.side;
      stage.style.left = Math.round(left) + "px";
      stage.style.top =
        Math.round(clamp(best.y, inset, pageHeight - h - inset)) + "px";
      stage.style.setProperty(
        "--tip",
        clamp(best.tip - left, 23, w - 23) + "px",
      );
    }
    function hide() {
      clearTimeout(leaveTimer);
      cancelAnimationFrame(animation);
      if (current) {
        current.classList.remove("is-current");
        current.removeAttribute("aria-describedby");
      }
      current = null;
      stage.classList.remove("is-open");
      stage.setAttribute("aria-hidden", "true");
    }
    function show(sentence, point) {
      clearTimeout(leaveTimer);
      if (sentence === current) return;
      hide();
      current = sentence;
      const name = sentence.dataset.scene;
      const [index, viewBox, description] = charts[name];
      svg.setAttribute("viewBox", viewBox);
      illustrations.forEach(
        (g, i) => (g.style.display = i === index ? "" : "none"),
      );
      stage.setAttribute("aria-label", description);
      stage.setAttribute("aria-hidden", "false");
      sentence.setAttribute("aria-describedby", stage.id);
      sentence.classList.add("is-current");
      place(sentence, point);
      const start = performance.now();
      function animate(now) {
        const time = reduce.matches ? 3 : (now - start) / 1000;
        pose(name, time);
        if (time < 2.4) animation = requestAnimationFrame(animate);
      }
      animate(start);
      stage.classList.add("is-open");
    }
    const pointOf = (event) => ({ x: event.clientX, y: event.clientY });
    for (const sentence of sentences) {
      sentence.tabIndex = 0;
      sentence.addEventListener("pointerenter", (event) => {
        if (event.pointerType !== "touch" && !event.buttons)
          show(sentence, pointOf(event));
      });
      sentence.addEventListener("pointerleave", (event) => {
        if (event.pointerType !== "touch" && current === sentence)
          leaveTimer = setTimeout(hide, 75);
      });
      sentence.addEventListener("focus", () => {
        if (sentence.matches(":focus-visible")) show(sentence);
      });
      sentence.addEventListener("blur", () => {
        if (current === sentence) hide();
      });
      sentence.addEventListener("click", (event) => {
        if (!getSelection().isCollapsed) return;
        if (current === sentence && event.pointerType === "touch") hide();
        else show(sentence, event.detail ? pointOf(event) : null);
      });
      sentence.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          if (current === sentence) hide();
          else show(sentence);
        }
      });
    }
    document.addEventListener("pointerdown", (event) => {
      if (current && !current.contains(event.target)) hide();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") hide();
    });
    window.addEventListener("blur", hide);
    window.addEventListener("resize", hide);
    window.addEventListener("scroll", hide, { passive: true });
  }

  renderAbstractBubbles();
})();
