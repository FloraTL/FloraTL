export function selectRegion(): Promise<{ x: number; y: number; width: number; height: number } | null> {
  return new Promise(resolve => {
    const shade = document.createElement("div"), box = document.createElement("div");
    shade.dataset.witOverlay = "selection";
    Object.assign(shade.style, { position: "fixed", inset: "0", zIndex: "2147483647", cursor: "crosshair", background: "rgba(0,0,0,.14)" });
    Object.assign(box.style, { position: "fixed", border: "2px solid #38bdf8", background: "rgba(56,189,248,.12)", pointerEvents: "none" });
    shade.appendChild(box); document.documentElement.appendChild(shade);
    let start: { x: number; y: number } | null = null;
    const cleanup = (value: { x: number; y: number; width: number; height: number } | null) => { shade.remove(); resolve(value); };
    shade.onmousedown = event => { start = { x: event.clientX, y: event.clientY }; };
    shade.onmousemove = event => { if (!start) return; const x = Math.min(start.x, event.clientX), y = Math.min(start.y, event.clientY); Object.assign(box.style, { left: `${x}px`, top: `${y}px`, width: `${Math.abs(event.clientX-start.x)}px`, height: `${Math.abs(event.clientY-start.y)}px` }); };
    shade.onmouseup = event => { if (!start) return cleanup(null); const rect = { x: Math.min(start.x,event.clientX), y: Math.min(start.y,event.clientY), width: Math.abs(event.clientX-start.x), height: Math.abs(event.clientY-start.y) }; cleanup(rect.width > 8 && rect.height > 8 ? rect : null); };
    shade.oncontextmenu = event => { event.preventDefault(); cleanup(null); };
  });
}

