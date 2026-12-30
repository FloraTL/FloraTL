/* Drawings of the garden: the flower of the icon and what grows around it. Text inside them comes from the string file. */
const PETAL = "M32 28C22 20 23 9 32 2 41 9 42 20 32 28z";
/** A flower with its middle at x, y. */
const flower = (x, y, size, fill, heart = "#a5360a", count = 6) => `<g transform="translate(${x - size / 2} ${y - size / 2}) scale(${size / 64})"><g fill="${fill}">${
  Array.from({ length: count }, (_, index) => `<path d="${PETAL}" transform="rotate(${360 / count * index} 32 32)"/>`).join("")}</g><circle cx="32" cy="32" r="6" fill="${heart}"/></g>`;
const leaf = (x, y, turn, fill, size = 1) => `<path d="M0 0C6-18 24-24 42-20 38-2 20 8 0 0z" fill="${fill}" transform="translate(${x} ${y}) rotate(${turn}) scale(${size})"/>`;

const THINGS = {
  home: flower(60, 60, 122, "#ff8a4c", "#ffe3b0"),
  names: `<path d="M20 6h64l18 18v90H20z" fill="#fff"/><path d="M84 6v18h18z" fill="#c4ddd0"/><path d="M60 92V52" stroke="#2c8464" stroke-width="6"/>${leaf(60, 82, 0, "#2c8464", .7)}${flower(60, 42, 48, "#ff8a4c")}<path d="M38 102h46" stroke="#17332b" stroke-width="6" stroke-linecap="round"/>`,
  fonts: `<path d="M12 40q0-16 16-16h70v76q0 16-16 16H12z" fill="#fff"/><path d="M28 50h26q0 30-24 44M74 40v64M74 70h14" fill="none" stroke="#17332b" stroke-width="9" stroke-linecap="round"/>${leaf(78, 26, -14, "#8fe0b4", .95)}`,
  read: `<path d="M28 12h64q20 0 20 20v38q0 20-20 20H58L34 112V90h-6Q8 90 8 70V32q0-20 20-20z" fill="#fff"/>${flower(60, 51, 68, "#ff8a4c", "#ffe3b0")}`,
  link: `<g fill="none" stroke-width="13"><rect x="10" y="44" width="62" height="38" rx="19" stroke="#fff"/><path d="M60 82h31a19 19 0 0 0 0-38H67" stroke="#ff8a4c" stroke-linecap="round"/></g>${leaf(50, 38, -6, "#8fe0b4", .95)}`,
  disk: `<path d="M60 72V34" stroke="#8fe0b4" stroke-width="7"/>${leaf(60, 48, -8, "#8fe0b4", 1.050)}<g transform="matrix(-1 0 0 1 120 0)">${leaf(60, 60, -4, "#8fe0b4", .95)}</g><path d="M22 66h76v16H22z" fill="#ffc063"/><path d="M28 82h64l-9 34H37z" fill="#ff8a4c"/>`,
  set: `<path d="M40 48h50v58q0 8-8 8H48q-8 0-8-8z" fill="#ffc063"/><path d="M42 92 16 50" stroke="#ffc063" stroke-width="11"/><path d="M4 50 28 36l6 11L10 61z" fill="#fff"/><path d="M88 58q24 0 22 20t-22 20" fill="none" stroke="#fff" stroke-width="8"/><path d="M46 48q0-26 20-26t20 26" fill="none" stroke="#fff" stroke-width="8"/>${flower(66, 80, 38, "#ff7a38", "#fff")}`,
};
const thing = name => `<svg class="ob" viewBox="0 0 120 120" aria-hidden="true">${THINGS[name]}</svg>`;

/** The round window whose flower opens while translation is on. */
const bloom = () => {
  const petals = Array.from({ length: 6 }, (_, index) => index * 60);
  const bars = petals.slice(0, 3).map(turn => `<path d="M100 0V200M58 0V200M142 0V200M16 0V200M184 0V200" transform="rotate(${turn} 100 100)"/>`).join("");
  const ring = from => petals.map(turn => `<path class="petal" style="--r:${turn + from}deg" d="M100 98C70 74 74 42 100 20 126 42 130 74 100 98z"/>`).join("");
  return `<svg viewBox="0 0 200 200" aria-hidden="true"><defs><radialGradient id="dawn" gradientUnits="userSpaceOnUse" cx="100" cy="100" r="82"><stop offset=".2" stop-color="#ffa351"/><stop offset="1" stop-color="#d94a12"/></radialGradient><clipPath id="round"><circle cx="100" cy="100" r="92"/></clipPath></defs>
<circle class="pane" cx="100" cy="100" r="92"/><g class="bars" clip-path="url(#round)">${bars}</g><circle class="rim" cx="100" cy="100" r="94"/>
<g class="head"><g>${ring(0)}</g><g class="inner">${ring(30)}</g><circle class="heart" cx="100" cy="100" r="9"/></g></svg>`;
};

/** A pressed plant for each of the last works. */
const PLANTS = [["#e8601f", 6], ["#c23d68", 5], ["#7b5cb8", 8]];
const plant = index => {
  const [colour, count] = PLANTS[index % PLANTS.length];
  return `<svg viewBox="0 0 84 116" aria-hidden="true"><path d="M42 112C44 88 38 70 42 40" fill="none" stroke="#2c8464" stroke-width="3.500" stroke-linecap="round"/>${leaf(41, 88, -8, "#2c8464", .7)}<g transform="matrix(-1 0 0 1 84 0)">${leaf(43, 74, -14, "#5fa886", .62)}</g>${flower(42, 36, 58, colour, "#ffe3b0", count)}</svg>`;
};

const steps = t => {
  const bar = `<rect width="200" height="24" fill="#e8eaed"/><text x="10" y="16">${t.picExtensions}</text>`;
  const ring = 'fill="none" stroke="#d3164a" stroke-width="3"';
  return [
    `${bar}<text x="145" y="54" text-anchor="end">${t.picDev}</text><rect x="160" y="42" width="28" height="15" rx="8" fill="#0b57d0"/><circle cx="180" cy="49.500" r="5.500" fill="#fff"/><circle cx="174" cy="49.500" r="23" ${ring}/>`,
    `${bar}<rect x="12" y="42" width="176" height="28" rx="14" fill="#fff" stroke="#0b57d0"/><text x="100" y="60" text-anchor="middle">${t.picLoad}</text><rect x="5" y="35" width="190" height="42" rx="20" ${ring}/>`,
    `<rect x="10" y="20" width="180" height="28" rx="4" fill="#fff" stroke="#888"/><text x="18" y="38">…\\extension</text><rect x="110" y="70" width="80" height="26" rx="4" fill="#0b57d0"/><text x="150" y="87" text-anchor="middle" style="fill:#fff">${t.picSelect}</text>`,
  ].map(inside => `<svg class="step" viewBox="0 0 200 110" aria-hidden="true">${inside}</svg>`);
};
