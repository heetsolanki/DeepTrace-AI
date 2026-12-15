// Nested contour lines form the illustrative fingerprint in the empty output panel.
const ridges = Array.from({ length: 23 }, (_, i) => {
  const r = 5 + i * 3.2
  const start = 1.45 + 0.37 * Math.sin(i * 0.65)
  const gap = i < 4 ? 1.1 : 0.26 + 0.32 * Math.cos(i / 6) ** 2
  const points = Array.from({ length: 101 }, (_, j) => {
    const a = start + (Math.PI * 2 - gap) * j / 100
    const x = 120 + r * Math.cos(a) * (0.88 - 0.13 * Math.sin(a)) + 5 * Math.sin(2*a + r/45)
    const y = 110 + r * Math.sin(a) * 1.13 + 0.13 * r * Math.cos(a) + 4 * Math.cos(a*3 + r/22)
    return (j ? 'L' : 'M') + x.toFixed(2) + ',' + y.toFixed(2)
  })
  return points.join(' ')
})
export default function ScanField() {
  return <div className="scanfield" aria-hidden="true">
    <svg viewBox="0 0 240 220" className="fingerprint">
      <defs><linearGradient id="ridge" x1="0" y1="0" x2="1" y2="1" gradientUnits="objectBoundingBox">
        <stop stopColor="#227673"/><stop offset=".49" stopColor="#80e7cf"/><stop offset="1" stopColor="#235d62"/>
      </linearGradient></defs>
      <g transform="rotate(16 120 110)" fill="none" stroke="url(#ridge)" strokeWidth="1.45" strokeLinecap="round">
        {ridges.map((d, i) => <path key={i} d={d}/>)}
      </g>
      <path d="M38 55V36h20m124 0h20v19m0 110v19h-20m-124 0H38v-19" fill="none" stroke="#559c92" strokeWidth="1.3" />
    </svg>
    <span className="scanline" />
  </div>
}
