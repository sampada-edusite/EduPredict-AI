import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, Database, FileSpreadsheet, FlaskConical, PlayCircle, ShieldCheck, Trash2, UploadCloud, Wand2, XCircle } from 'lucide-react'
import { api, errorMessage } from '../lib/api'
import { useApi } from '../lib/hooks'
import { dateTime } from '../lib/format'
import { Badge, Card, CardHeader, ConfirmDialog, EmptyState, ErrorState, LoadingBlock, Modal, PageHeader, Progress, Spinner, cx } from '../components/ui'
import { useToast } from '../components/Toast'

function ValidationReport({ validation, mapping }) {
  return (
    <div className="space-y-4">
      <div className={cx('flex items-center gap-2 rounded-xl p-3 text-sm font-semibold', validation.passed ? 'bg-success-soft text-success' : 'bg-risk-soft text-risk-ink')}>
        {validation.passed ? <CheckCircle2 size={18} /> : <XCircle size={18} />}
        {validation.passed ? 'Validation passed' : 'Validation failed'} · {validation.n_rows} rows · profile “{mapping.profile}”
      </div>
      {validation.errors.length > 0 && <ul className="list-disc space-y-1 pl-5 text-xs text-risk-ink">{validation.errors.map((e) => <li key={e}>{e}</li>)}</ul>}
      {validation.warnings.length > 0 && <ul className="list-disc space-y-1 pl-5 text-xs text-warning-ink">{validation.warnings.map((e) => <li key={e}>{e}</li>)}</ul>}
      <div>
        <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Column mapping</h4>
        <div className="grid gap-1.5 text-xs">
          {Object.entries(mapping.column_mapping || {}).map(([k, v]) => (
            <div key={k} className="flex gap-2 rounded-lg bg-canvas px-3 py-1.5"><span className="font-mono text-primary">{k}</span><span className="text-muted">←</span><span className="text-ink-2">{v}</span></div>
          ))}
          {!Object.keys(mapping.column_mapping || {}).length && <p className="text-muted">No columns matched the canonical schema.</p>}
        </div>
        {mapping.unavailable_features?.length > 0 && <p className="mt-2 text-xs text-muted">Unavailable (left empty, not used for training): {mapping.unavailable_features.join(', ')}</p>}
        {mapping.assumptions?.length > 0 && <ul className="mt-2 list-disc pl-5 text-[11px] text-muted">{mapping.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>}
      </div>
      <details className="rounded-xl border border-line p-3 text-xs">
        <summary className="cursor-pointer font-semibold text-ink">All checks ({validation.checks.length})</summary>
        <ul className="mt-2 space-y-1">
          {validation.checks.map((c) => (
            <li key={c.check} className="flex items-center gap-2">
              {c.passed ? <CheckCircle2 size={13} className="text-success" /> : c.severity === 'error' ? <XCircle size={13} className="text-risk-ink" /> : <AlertTriangle size={13} className="text-warning-ink" />}
              <span className="font-mono">{c.check}</span><span className="text-muted">{c.detail}</span>
            </li>
          ))}
        </ul>
      </details>
    </div>
  )
}

function Preview({ rows }) {
  if (!rows?.length) return null
  const cols = Object.keys(rows[0])
  return (
    <div className="overflow-x-auto rounded-xl border border-line">
      <table className="w-full text-xs">
        <thead className="bg-canvas"><tr>{cols.map((c) => <th key={c} className="px-3 py-2 text-left font-semibold text-muted">{c}</th>)}</tr></thead>
        <tbody className="divide-y divide-line">{rows.map((r, i) => <tr key={i}>{cols.map((c) => <td key={c} className="whitespace-nowrap px-3 py-1.5 text-ink-2">{r[c] ?? '—'}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

export default function Datasets() {
  const toast = useToast()
  const { data, error, loading, reload } = useApi(() => api.datasets(), [])
  const [drag, setDrag] = useState(false)
  const [progress, setProgress] = useState(null)
  const [report, setReport] = useState(null)
  const [confirm, setConfirm] = useState(null)
  const [busy, setBusy] = useState(null)
  const inputRef = useRef(null)

  const upload = async (file) => {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.csv')) { toast.error('Unsupported file', 'Please upload a .csv file.'); return }
    setProgress(0)
    try {
      const res = await api.uploadDataset(file, setProgress)
      setReport(res)
      toast[res.validation.passed ? 'success' : 'warning'](res.validation.passed ? 'Dataset uploaded & validated' : 'Uploaded with validation issues', `${res.n_rows} rows · ${file.name}`)
      reload({ silent: true })
    } catch (err) {
      toast.error('Upload failed', errorMessage(err))
    } finally {
      setProgress(null)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  const run = async (key, fn, ok) => {
    setBusy(key)
    try { const r = await fn(); ok(r); reload({ silent: true }) } catch (err) { toast.error('Action failed', errorMessage(err)) } finally { setBusy(null) }
  }

  return (
    <div>
      <PageHeader eyebrow="Data" title="Dataset Management" subtitle="Upload student CSV files, inspect how they map to the model schema, validate them, and choose the training dataset (versioned with DVC)." />

      {error ? <Card><ErrorState message={error} onRetry={reload} /></Card> : loading ? <Card><LoadingBlock /></Card> : (
        <>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {data.builtin.map((d) => (
              <Card key={d.key} className="card-hover p-5">
                <div className="flex items-start gap-3">
                  <span className={cx('grid h-11 w-11 shrink-0 place-items-center rounded-xl', d.real_data ? 'bg-lavender text-primary' : 'bg-warning-soft text-warning-ink')}>
                    {d.real_data ? <Database size={20} /> : <FlaskConical size={20} />}
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="font-semibold">{d.name}</h3>
                      {d.real_data ? <Badge tone="primary">Real · anonymised</Badge> : <Badge tone="warning" icon={AlertTriangle}>SYNTHETIC</Badge>}
                      {d.dvc_tracked && <Badge tone="neutral" icon={ShieldCheck}>DVC tracked</Badge>}
                      {d.active && <Badge tone="success" icon={CheckCircle2}>Active training source</Badge>}
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-muted">{d.description}</p>
                    <p className="mt-2 text-xs text-ink-2">{d.n_rows} rows · {d.files.join(', ') || 'no files'}</p>
                  </div>
                </div>
                {!d.active && (
                  <button className="btn-secondary mt-4 w-full" disabled={busy === d.key} onClick={() => run(d.key, () => api.activateBuiltin(d.key), (r) => toast.success('Training source changed', r.next_step))}>
                    {busy === d.key ? <Spinner size={15} /> : <PlayCircle size={15} />} Use for training
                  </button>
                )}
              </Card>
            ))}
          </div>

          <Card className="mt-6">
            <CardHeader icon={UploadCloud} title="Upload a CSV dataset" subtitle="Comma- or semicolon-separated · max 5 MB · columns are auto-mapped to the model schema" />
            <div className="p-5">
              <label
                onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
                onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files?.[0]) }}
                className={cx('flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-colors', drag ? 'border-primary bg-lavender' : 'border-lavender-2 hover:border-secondary hover:bg-canvas')}
              >
                <input ref={inputRef} type="file" accept=".csv,text/csv" className="sr-only" onChange={(e) => upload(e.target.files?.[0])} />
                <span className="grid h-14 w-14 place-items-center rounded-2xl bg-lavender text-primary"><UploadCloud size={26} /></span>
                <p className="mt-3 text-sm font-semibold">Drop a CSV here or <span className="text-primary">browse</span></p>
                <p className="mt-1 max-w-lg text-xs text-muted">
                  Expected columns: student_id, student_name, study_hours_per_week, attendance_pct, previous_marks, assignments_completed_pct, sleep_hours_per_day, extracurricular_level, family_income_category and (for training) result = Pass / At Risk. UCI-format files are recognised automatically.
                </p>
                {progress !== null && <div className="mt-4 w-64"><Progress value={progress} /><p className="mt-1 text-xs text-muted">Uploading & validating… {progress}%</p></div>}
              </label>
              <p className="mt-3 text-[11px] text-muted">Uploads are stored in <code>data/uploads/</code>, which is excluded from Git. Do not upload files containing personal information you are not permitted to process.</p>
            </div>
          </Card>

          <Card className="mt-6">
            <CardHeader icon={FileSpreadsheet} title="Uploaded datasets" subtitle={`${data.uploads.length} file(s)`} />
            {!data.uploads.length ? <EmptyState compact icon={FileSpreadsheet} title="No uploads yet" description="Uploaded datasets will be listed here with their validation status." /> : (
              <ul className="divide-y divide-line px-5 pb-2 pt-2">
                {data.uploads.map((u) => (
                  <li key={u.id} className="flex flex-col gap-3 py-4 md:flex-row md:items-center">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <p className="truncate font-medium text-ink">{u.filename}</p>
                        {u.validation.passed ? <Badge tone="success" icon={CheckCircle2}>Valid</Badge> : <Badge tone="risk" icon={XCircle}>Invalid</Badge>}
                        <Badge tone="neutral">{u.has_target ? 'Labelled' : 'Unlabelled'}</Badge>
                        {u.active && <Badge tone="primary">Active training source</Badge>}
                      </div>
                      <p className="mt-1 text-xs text-muted">{u.n_rows} rows · {u.n_columns} columns · profile {u.profile} · {dateTime(u.uploaded_at)}</p>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button className="btn-secondary !py-1.5 text-xs" onClick={() => run(`v${u.id}`, () => api.dataset(u.id), (r) => setReport({ ...r, mapping: r.mapping, validation: r.validation, preview: r.preview }))}>Report</button>
                      <button className="btn-secondary !py-1.5 text-xs" disabled={busy === `b${u.id}` || !u.validation.passed} onClick={() => run(`b${u.id}`, () => api.batchPredict(u.id), (r) => toast.success('Batch prediction complete', `${r.predicted} students · ${r.at_risk} at risk · ${r.pass} pass`))}>
                        {busy === `b${u.id}` ? <Spinner size={14} /> : <Wand2 size={14} />} Batch predict
                      </button>
                      <button className="btn-secondary !py-1.5 text-xs" disabled={!u.has_target || !u.validation.passed || u.active || busy === `a${u.id}`} title={!u.has_target ? 'Needs a result column' : ''} onClick={() => run(`a${u.id}`, () => api.activateDataset(u.id), (r) => toast.success('Training source changed', r.next_step))}>
                        <PlayCircle size={14} /> Use for training
                      </button>
                      <button className="btn-ghost !p-2 hover:!bg-risk-soft hover:!text-risk-ink" aria-label="Delete dataset" onClick={() => setConfirm(u)}><Trash2 size={15} /></button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Card>
          <p className="mt-3 text-xs text-muted">After changing the training source, retrain from the <Link to="/pipeline" className="font-semibold text-primary">MLOps Pipeline</Link> page (runs <code>dvc repro</code>).</p>
        </>
      )}

      <Modal open={!!report} onClose={() => setReport(null)} title={`Dataset report${report?.filename ? ` – ${report.filename}` : ''}`} wide>
        {report && (
          <div className="space-y-5">
            <ValidationReport validation={report.validation} mapping={report.mapping} />
            {report.preview && <div><h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Mapped preview (first rows)</h4><Preview rows={report.preview} /></div>}
          </div>
        )}
      </Modal>
      <ConfirmDialog open={!!confirm} danger title="Delete dataset?" confirmLabel="Delete"
        message={confirm ? `Delete “${confirm.filename}” and its stored file? Predictions already made from it are kept.` : ''}
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          try { await api.deleteDataset(confirm.id); toast.success('Dataset deleted'); setConfirm(null); reload() } catch (err) { toast.error('Delete failed', errorMessage(err)) }
        }} />
    </div>
  )
}
