import { useEffect, useState } from 'react'
import { ArrowDown, ArrowUp, Database, Eye, Plus, Search, Trash2, UserPlus, Users, Zap } from 'lucide-react'
import { api, errorMessage } from '../lib/api'
import { useApi } from '../lib/hooks'
import { dateOnly, dateTime } from '../lib/format'
import { Card, ConfirmDialog, EmptyState, ErrorState, LoadingBlock, Modal, PageHeader, ResultBadge, Spinner, cx } from '../components/ui'
import { useToast } from '../components/Toast'
import { FIELDS, validate } from './Predict'
import { FEATURE_DISPLAY } from '../components/PredictionDetail'

const PAGE = 15

export default function Students() {
  const toast = useToast()
  const [search, setSearch] = useState('')
  const [debounced, setDebounced] = useState('')
  const [result, setResult] = useState('')
  const [sort, setSort] = useState({ key: 'created_at', order: 'desc' })
  const [page, setPage] = useState(0)
  const [adding, setAdding] = useState(false)
  const [viewing, setViewing] = useState(null)
  const [deleting, setDeleting] = useState(null)
  const [fsBusy, setFsBusy] = useState(null)

  useEffect(() => {
    const t = setTimeout(() => { setDebounced(search); setPage(0) }, 300)
    return () => clearTimeout(t)
  }, [search])

  const { data, error, loading, reload } = useApi(
    () => api.students({ search: debounced, result, sort: sort.key, order: sort.order, limit: PAGE, offset: page * PAGE }),
    [debounced, result, sort.key, sort.order, page],
  )
  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1

  const sortBy = (key) => { setSort((s) => ({ key, order: s.key === key && s.order === 'desc' ? 'asc' : 'desc' })); setPage(0) }
  const SortIcon = ({ k }) => (sort.key === k ? (sort.order === 'asc' ? <ArrowUp size={12} /> : <ArrowDown size={12} />) : null)

  const predictFromStore = async (s) => {
    setFsBusy(s.student_id)
    try {
      const res = await api.predictFromFeatureStore(s.student_id)
      toast.success(`${res.student_name}: ${res.predicted_result.toUpperCase()}`, `Features fetched from the Feast online store · ${(res.confidence * 100).toFixed(0)}% confidence`)
      reload({ silent: true })
    } catch (err) {
      toast.error('Feature-store prediction failed', errorMessage(err))
    } finally {
      setFsBusy(null)
    }
  }

  return (
    <div>
      <PageHeader
        eyebrow="Records"
        title="Students"
        subtitle="Student records stored in SQLite. Records are created from predictions, batch imports or added manually."
        actions={<button className="btn-primary" onClick={() => setAdding(true)}><UserPlus size={16} /> Add student</button>}
      />
      <Card>
        <div className="flex flex-col gap-3 p-5 md:flex-row md:items-center">
          <div className="relative flex-1">
            <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
            <input className="input !pl-9" placeholder="Search by name or student ID" value={search} onChange={(e) => setSearch(e.target.value)} aria-label="Search students" />
          </div>
          <select className="input md:!w-52" value={result} onChange={(e) => { setResult(e.target.value); setPage(0) }} aria-label="Filter by latest result">
            <option value="">All students</option>
            <option value="Pass">Latest: Pass</option>
            <option value="At Risk">Latest: At Risk</option>
            <option value="Not predicted">Not predicted yet</option>
          </select>
        </div>
        {error ? (
          <ErrorState message={error} onRetry={reload} />
        ) : loading && !data ? (
          <LoadingBlock rows={6} />
        ) : !data.items.length ? (
          <EmptyState icon={Users} title={debounced || result ? 'No students match your filters' : 'No students yet'}
            description={debounced || result ? 'Try a different search.' : 'Add a student, make a prediction, or batch-import a dataset.'}
            action={!debounced && !result && <button className="btn-primary" onClick={() => setAdding(true)}><Plus size={15} /> Add student</button>} />
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[900px]">
                <thead className="border-y border-line bg-canvas/70">
                  <tr>
                    {[['student_id', 'Student ID'], ['name', 'Name'], ['study_hours_per_week', 'Study h/wk'], ['attendance_pct', 'Attendance'], ['previous_marks', 'Prev. marks']].map(([k, l]) => (
                      <th key={k} className="table-th"><button className="inline-flex items-center gap-1 uppercase hover:text-primary" onClick={() => sortBy(k)}>{l} <SortIcon k={k} /></button></th>
                    ))}
                    <th className="table-th">Latest result</th>
                    <th className="table-th"><button className="inline-flex items-center gap-1 uppercase hover:text-primary" onClick={() => sortBy('probability_at_risk')}>P(At Risk) <SortIcon k="probability_at_risk" /></button></th>
                    <th className="table-th"><button className="inline-flex items-center gap-1 uppercase hover:text-primary" onClick={() => sortBy('created_at')}>Added <SortIcon k="created_at" /></button></th>
                    <th className="table-th text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className={cx('divide-y divide-line transition-opacity', loading && 'opacity-60')}>
                  {data.items.map((s) => (
                    <tr key={s.student_id} className="hover:bg-canvas/60">
                      <td className="table-td font-mono text-xs">{s.student_id}</td>
                      <td className="table-td"><p className="font-medium text-ink">{s.name}</p><p className="text-[11px] text-muted">{s.source}</p></td>
                      <td className="table-td">{s.study_hours_per_week ?? '—'}</td>
                      <td className="table-td">{s.attendance_pct != null ? `${s.attendance_pct}%` : '—'}</td>
                      <td className="table-td">{s.previous_marks != null ? `${s.previous_marks}%` : '—'}</td>
                      <td className="table-td"><ResultBadge result={s.latest_result} /></td>
                      <td className="table-td font-semibold text-ink">{s.latest_probability_at_risk != null ? `${(s.latest_probability_at_risk * 100).toFixed(0)}%` : '—'}</td>
                      <td className="table-td text-xs">{dateOnly(s.created_at)}</td>
                      <td className="table-td">
                        <div className="flex justify-end gap-1">
                          <button className="btn-ghost !p-2" title="View details" aria-label={`View ${s.name}`} onClick={() => setViewing(s.student_id)}><Eye size={15} /></button>
                          <button className="btn-ghost !p-2" title="Predict using features from the Feast online store" aria-label={`Predict ${s.name} from feature store`} disabled={fsBusy === s.student_id} onClick={() => predictFromStore(s)}>
                            {fsBusy === s.student_id ? <Spinner size={15} /> : <Zap size={15} />}
                          </button>
                          <button className="btn-ghost !p-2 hover:!bg-risk-soft hover:!text-risk-ink" title="Delete" aria-label={`Delete ${s.name}`} onClick={() => setDeleting(s)}><Trash2 size={15} /></button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="flex items-center justify-between px-5 py-3 text-xs text-muted">
              <span>{data.total} students · page {page + 1} of {pages}</span>
              <div className="flex gap-2">
                <button className="btn-secondary !px-3 !py-1.5 text-xs" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
                <button className="btn-secondary !px-3 !py-1.5 text-xs" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>Next</button>
              </div>
            </div>
          </>
        )}
      </Card>
      <p className="mt-3 flex items-center gap-1.5 text-xs text-muted"><Zap size={13} /> uses the Feast online store: the student's features are fetched by ID from the feature store, not from this table.</p>

      <AddStudentModal open={adding} onClose={() => setAdding(false)} onSaved={() => { setAdding(false); reload() }} />
      <StudentDetail id={viewing} onClose={() => setViewing(null)} />
      <ConfirmDialog
        open={!!deleting}
        danger
        title="Delete student?"
        message={deleting ? `This permanently deletes ${deleting.name} (${deleting.student_id}) and all of their saved predictions.` : ''}
        confirmLabel="Delete student"
        onCancel={() => setDeleting(null)}
        onConfirm={async () => {
          try {
            const r = await api.deleteStudent(deleting.student_id)
            toast.success('Student deleted', `${r.deleted_predictions} predictions removed`)
            setDeleting(null)
            reload()
          } catch (err) {
            toast.error('Delete failed', errorMessage(err))
          }
        }}
      />
    </div>
  )
}

function AddStudentModal({ open, onClose, onSaved }) {
  const toast = useToast()
  const empty = { student_name: '', student_id: '', ...Object.fromEntries(FIELDS.map((f) => [f.key, ''])) }
  const [form, setForm] = useState(empty)
  const [errors, setErrors] = useState({})
  const [saving, setSaving] = useState(false)
  useEffect(() => { if (open) { setForm(empty); setErrors({}) } }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

  const save = async () => {
    const errs = validate(form)
    setErrors(errs)
    if (Object.keys(errs).length) return
    setSaving(true)
    try {
      await api.addStudent({
        student_name: form.student_name.trim(), student_id: form.student_id.trim(),
        ...Object.fromEntries(FIELDS.map((f) => [f.key, f.type === 'number' ? Number(form[f.key]) : form[f.key]])),
      })
      toast.success('Student added', `${form.student_name} saved to the database and feature store`)
      onSaved()
    } catch (err) {
      toast.error('Could not add student', errorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Modal open={open} onClose={onClose} title="Add student" wide
      footer={<><button className="btn-secondary" onClick={onClose}>Cancel</button><button className="btn-primary" disabled={saving} onClick={save}>{saving && <Spinner size={15} className="!text-white" />} Save student</button></>}>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {[['student_name', 'Student Name', 'text'], ['student_id', 'Student ID', 'text']].map(([k, l]) => (
          <div key={k}>
            <label className="label" htmlFor={`add-${k}`}>{l}</label>
            <input id={`add-${k}`} className={cx('input', errors[k] && 'input-error')} value={form[k]} onChange={(e) => setForm({ ...form, [k]: e.target.value })} />
            {errors[k] && <p className="mt-1 text-xs text-risk-ink">{errors[k]}</p>}
          </div>
        ))}
        {FIELDS.map((f) => (
          <div key={f.key}>
            <label className="label" htmlFor={`add-${f.key}`}>{f.label}{f.unit && <span className="text-muted">({f.unit})</span>}</label>
            {f.type === 'select' ? (
              <select id={`add-${f.key}`} className={cx('input', errors[f.key] && 'input-error')} value={form[f.key]} onChange={(e) => setForm({ ...form, [f.key]: e.target.value })}>
                <option value="">Select…</option>
                {f.options.map((o) => <option key={o}>{o}</option>)}
              </select>
            ) : (
              <input id={`add-${f.key}`} type="number" min={f.min} max={f.max} step={f.step} className={cx('input', errors[f.key] && 'input-error')} value={form[f.key]} onChange={(e) => setForm({ ...form, [f.key]: e.target.value })} />
            )}
            {errors[f.key] && <p className="mt-1 text-xs text-risk-ink">{errors[f.key]}</p>}
          </div>
        ))}
      </div>
    </Modal>
  )
}

function StudentDetail({ id, onClose }) {
  const [data, setData] = useState(null)
  const [features, setFeatures] = useState(null)
  const [error, setError] = useState(null)
  useEffect(() => {
    if (!id) return
    setData(null); setError(null); setFeatures(null)
    api.student(id).then(setData).catch((e) => setError(errorMessage(e)))
    api.onlineFeatures(id).then(setFeatures).catch((e) => setFeatures({ error: errorMessage(e) }))
  }, [id])
  return (
    <Modal open={!!id} onClose={onClose} title="Student details" wide>
      {error ? <ErrorState message={error} /> : !data ? <LoadingBlock rows={6} /> : (
        <div className="space-y-5">
          <div className="rounded-2xl bg-canvas p-4">
            <p className="text-base font-semibold">{data.name}</p>
            <p className="text-xs text-muted">{data.student_id} · added {dateTime(data.created_at)} · source {data.source}</p>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {Object.entries(FEATURE_DISPLAY).map(([k, [label, unit]]) => (
              <div key={k} className="rounded-xl border border-line p-3">
                <p className="text-[11px] text-muted">{label}</p>
                <p className="text-sm font-semibold">{data[k] ?? '—'}{data[k] != null && unit}</p>
              </div>
            ))}
          </div>
          <div className="rounded-xl border border-line p-3 text-xs">
            <p className="mb-1 flex items-center gap-1.5 font-semibold text-ink"><Database size={14} className="text-primary" /> Feast online store</p>
            {!features ? <span className="text-muted">Looking up…</span> : features.error ? <span className="text-muted">{features.error}</span> : (
              <span className="text-ink-2">Found in feature view <b>{features.feature_view}</b>: attendance {features.attendance_pct ?? '—'}%, previous marks {features.previous_marks ?? '—'}%, study {features.study_hours_per_week ?? '—'} h/wk</span>
            )}
          </div>
          <div>
            <h4 className="mb-2 text-sm font-semibold">Prediction history ({data.predictions.length})</h4>
            {!data.predictions.length ? <p className="text-xs text-muted">No predictions for this student yet.</p> : (
              <ul className="divide-y divide-line rounded-xl border border-line">
                {data.predictions.map((p) => (
                  <li key={p.id} className="flex items-center gap-3 px-3 py-2.5 text-sm">
                    <ResultBadge result={p.predicted_result} />
                    <span className="text-ink-2">{(p.confidence * 100).toFixed(0)}% confidence</span>
                    <span className="ml-auto text-xs text-muted">{dateTime(p.created_at)} · {p.source}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </Modal>
  )
}
