const paths = {
  mark: 'M12 2 21 7v10l-9 5-9-5V7z M7 9l5-3 5 3v6l-5 3-5-3z M12 10v4l3-2',
  image: 'M3 5h18v14H3z M3 16l5-5 4 4 3-3 6 6 M15 9h.01',
  video: 'M3 6h12v12H3z M15 10l6-3v10l-6-3',
  upload: 'M12 16V3m-5 5 5-5 5 5 M4 15v5h16v-5',
  folder: 'M3 6h6l2 2h10v11H3z',
  scan: 'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5 M6 12h12',
  activity: 'M2 12h5l3-7 4 14 3-7h5',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M12 11v6 M12 7h.01',
  refresh: 'M20 10a8 8 0 1 0 0 6 M20 4v6h-6',
  shield: 'M12 2 4 5v6c0 5 4 8 8 11 4-3 8-6 8-11V5z M8 12l3 3 5-6',
  chip: 'M6 6h12v12H6z M9 2v4m6-4v4m0 12v4m-6-4v4M2 9h4m-4 6h4m12 0h4m-4-6h4 M9 9h6v6H9z',
  authentic: 'M12 2 4 5v6c0 5 4 8 8 11 4-3 8-6 8-11V5z M8.5 12.5 11 15l4.5-5.5',
  manipulated: 'M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z M12 9v4 M12 17h.01',
  inconclusive: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M9.5 9.5a2.5 2.5 0 0 1 4.5 1.5c0 1.5-2 2-2 3.2 M12 17h.01',
  stop: 'M7 7h10v10H7z',
  download: 'M12 3v12m-4-4 4 4 4-4 M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2',
}
export default function Icon({ name, size = 20, className = '' }) {
  return <svg aria-hidden="true" className={className} width={size} height={size} viewBox="0 0 24 24"
    fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[name]} />
  </svg>
}
