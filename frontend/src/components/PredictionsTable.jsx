import { useMemo, useState } from 'react'
import { ArrowDown, ArrowUp, ArrowUpDown, Eye, Search, TableProperties } from 'lucide-react'
import { Card, CardHeader, EmptyState, ResultBadge, cx } from './ui'
import { dateTime } from '../lib/format'

const COLUMNS = [
  { key: 'student_id', label: 'Student ID' },
  { key: 'student_name', label: 'Student Name' },
  { key: 'study_hours_per_week', label: 'Study Hours', suffix: ' h/wk' },
  { key: 'attendance_pct', label: 'Attendance', suffix: '%' },
  { key: 'previous_marks', label: 'Previous Marks', suffix: '%' },
  { key: 'predicted_result', label: 'Predicted Result' },
  { key: 'confidence', label: 'Confidence' },
]

export default function PredictionsTable({ rows, onView, title = 'Recent Student Predictions', pageSize = 8, emptyAction }) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('all')
  const [sort, setSort] = useState({ key: 'created_at', dir: 'desc' })
  const [page, setPage] = useState(0)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    let out = (rows || []).filter(
      (r) => (filter === 'all' || r.predicted_result === filter) &&
        (!q || r.student_name?.toLowerCase().includes(q) || r.student_id?.toLowerCase().includes(q)),
    )
    out = [...out].sort((a, b) => {
      const av = a[sort.key], bv = b[sort.key]
      if (av == null) return 1
      if (bv == null) return -1
      const cmp = typeof av === 'number' ? av - bv : String(av).localeCompare(String(bv))
      return sort.dir === 'asc' ? cmp : -cmp
    })
    return out
  }, [rows, query, filter, sort])

  const pages = Math.max(1, Math.ceil(filtered.length / pageSize))
  const current = Math.min(page, pages - 1)
  const visible = filtered.slice(current * pageSize, current * pageSize + pageSize)

  const toggleSort = (key) =>
    setSort((s) => ({ key, dir: s.key === key && s.dir === 'desc' ? 'asc' : 'desc' }))

  return (
    <Card>
      <CardHeader
        title={title}
        subtitle={`${filtered.length} of ${rows?.length ?? 0} predictions`}
        icon={TableProperties}
        action={
          <div className="hidden items-center gap-2 md:flex">
            <FilterControls query={query} setQuery={(v) => { setQuery(v); setPage(0) }} filter={filter} setFilter={(v) => { setFilter(v); setPage(0) }} />
          </div>
        }
      />
      <div className="mt-3 flex flex-col gap-2 px-5 md:hidden">
        <FilterControls query={query} setQuery={setQuery} filter={filter} setFilter={setFilter} />
      </div>
      {!rows?.length ? (
        <EmptyState title="No predictions recorded" description="Predictions made on the Predict Performance page or via batch prediction appear here." action={emptyAction} />
      ) : !filtered.length ? (
        <EmptyState compact icon={Search} title="No matching predictions" description="Try another search term or result filter." />
      ) : (
        <>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[860px]">
              <thead className="border-y border-line bg-canvas/70">
                <tr>
                  {COLUMNS.map((c) => (
                    <th key={c.key} className="table-th">
                      <button className="inline-flex items-center gap-1 uppercase hover:text-primary" onClick={() => toggleSort(c.key)}>
                        {c.label}
                        {sort.key === c.key ? (sort.dir === 'asc' ? <ArrowUp size={12} /> : <ArrowDown size={12} />) : <ArrowUpDown size={12} className="opacity-40" />}
                      </button>
                    </th>
                  ))}
                  <th className="table-th">
                    <button className="inline-flex items-center gap-1 uppercase hover:text-primary" onClick={() => toggleSort('created_at')}>
                      Date {sort.key === 'created_at' ? (sort.dir === 'asc' ? <ArrowUp size={12} /> : <ArrowDown size={12} />) : <ArrowUpDown size={12} className="opacity-40" />}
                    </button>
                  </th>
                  <th className="table-th text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {visible.map((r) => (
                  <tr key={r.id} className="transition-colors hover:bg-canvas/60">
                    <td className="table-td whitespace-nowrap font-mono text-xs">{r.student_id}</td>
                    <td className="table-td font-medium text-ink">{r.student_name}</td>
                    <td className="table-td">{r.study_hours_per_week ?? '—'}{r.study_hours_per_week != null && ' h/wk'}</td>
                    <td className="table-td">{r.attendance_pct ?? '—'}{r.attendance_pct != null && '%'}</td>
                    <td className="table-td">{r.previous_marks ?? '—'}{r.previous_marks != null && '%'}</td>
                    <td className="table-td"><ResultBadge result={r.predicted_result} /></td>
                    <td className="table-td">
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-16 overflow-hidden rounded-full bg-lavender">
                          <div className={cx('h-full rounded-full', r.predicted_result === 'Pass' ? 'bg-success' : 'bg-risk')} style={{ width: `${r.confidence * 100}%` }} />
                        </div>
                        <span className="font-semibold text-ink">{(r.confidence * 100).toFixed(0)}%</span>
                      </div>
                    </td>
                    <td className="table-td whitespace-nowrap text-xs">{dateTime(r.created_at)}</td>
                    <td className="table-td text-right">
                      <button className="btn-ghost !px-2.5 !py-1.5 text-xs" onClick={() => onView?.(r)}>
                        <Eye size={14} /> View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex items-center justify-between px-5 py-3 text-xs text-muted">
            <span>Page {current + 1} of {pages}</span>
            <div className="flex gap-2">
              <button className="btn-secondary !px-3 !py-1.5 text-xs" disabled={current === 0} onClick={() => setPage(current - 1)}>Previous</button>
              <button className="btn-secondary !px-3 !py-1.5 text-xs" disabled={current >= pages - 1} onClick={() => setPage(current + 1)}>Next</button>
            </div>
          </div>
        </>
      )}
    </Card>
  )
}

function FilterControls({ query, setQuery, filter, setFilter }) {
  return (
    <>
      <div className="relative">
        <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
        <input className="input !py-2 !pl-9 md:w-56" placeholder="Search name or ID" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search predictions" />
      </div>
      <select className="input !py-2 md:w-36" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter by result">
        <option value="all">All results</option>
        <option value="Pass">Pass</option>
        <option value="At Risk">At Risk</option>
      </select>
    </>
  )
}
