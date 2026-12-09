export const pct = (v, digits = 1) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(digits)}%`)
export const num = (v, digits = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
export const plain = (v, suffix = '') => (v === null || v === undefined ? '—' : `${v}${suffix}`)

export function dateTime(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  return d.toLocaleString(undefined, { day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}
export function dateOnly(iso) {
  if (!iso) return '—'
  return new Date(iso).toLocaleDateString(undefined, { day: '2-digit', month: 'short', year: 'numeric' })
}
export function relative(iso) {
  if (!iso) return 'never'
  const s = (Date.now() - new Date(iso).getTime()) / 1000
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return `${Math.floor(s / 86400)} d ago`
}
export function duration(sec) {
  if (sec === null || sec === undefined) return '—'
  if (sec < 1) return `${Math.round(sec * 1000)} ms`
  if (sec < 60) return `${sec.toFixed(1)} s`
  return `${Math.floor(sec / 60)} m ${Math.round(sec % 60)} s`
}

/** Download rows as a CSV file (client-side export). */
export function downloadCsv(filename, rows) {
  if (!rows?.length) return
  const cols = Object.keys(rows[0])
  const esc = (v) => {
    const s = v === null || v === undefined ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v)
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  const csv = [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n')
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

/** Charts animate only when the user has not asked for reduced motion. */
export const ANIMATE = typeof window === 'undefined' || !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

// chart tokens (validated with the dataviz palette validator - see docs)
export const CHART = {
  primary: '#6548DF',
  pass: '#20A58A',
  risk: '#E96B85',
  grid: '#ECEAF6',
  axis: '#7C849E',
  // sequential purple ramp, dark -> light (ordinal score bands)
  bands: ['#3B2A9E', '#6548DF', '#9279F5', '#C3B5FA', '#DAD4EE'],
}
