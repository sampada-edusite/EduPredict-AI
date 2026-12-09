import { useState } from 'react'
import { AlertCircle, BrainCircuit, Eye, History, RotateCcw, Sparkles, UserRound, Wand2 } from 'lucide-react'
import { api, errorMessage } from '../lib/api'
import { useApi } from '../lib/hooks'
import { dateTime } from '../lib/format'
import { Badge, Card, CardHeader, EmptyState, ErrorState, InfoTip, LoadingBlock, PageHeader, ResultBadge, Spinner, cx } from '../components/ui'
import PredictionResult from '../components/PredictionResult'
import PredictionDetail from '../components/PredictionDetail'
import { useToast } from '../components/Toast'

export const FIELDS = [
  { key: 'study_hours_per_week', label: 'Study Hours Per Week', type: 'number', min: 0, max: 80, step: 0.5, unit: 'h/week', placeholder: 'e.g. 10',
    tip: 'Average hours of self-study per week outside class (0–80).' },
  { key: 'attendance_pct', label: 'Attendance Percentage', type: 'number', min: 0, max: 100, step: 0.1, unit: '%', placeholder: 'e.g. 88',
    tip: 'Share of classes attended this term (0–100%).' },
  { key: 'previous_marks', label: 'Previous Marks', type: 'number', min: 0, max: 100, step: 0.1, unit: '%', placeholder: 'e.g. 64',
    tip: 'Most recent assessment result as a percentage (0–100).' },
  { key: 'assignments_completed_pct', label: 'Assignments Completed', type: 'number', min: 0, max: 100, step: 0.1, unit: '%', placeholder: 'e.g. 80',
    tip: 'Percentage of assigned coursework submitted (0–100%).' },
  { key: 'sleep_hours_per_day', label: 'Sleep Hours Per Day', type: 'number', min: 0, max: 24, step: 0.5, unit: 'h/day', placeholder: 'e.g. 7',
    tip: 'Typical hours of sleep per night (0–24).' },
  { key: 'extracurricular_level', label: 'Extracurricular Activity Level', type: 'select', options: ['No Activity', 'Low', 'Moderate', 'High'],
    tip: 'Involvement in sports, clubs or other activities outside the curriculum.' },
  { key: 'family_income_category', label: 'Family Income Category', type: 'select', options: ['Low', 'Middle', 'High'],
    tip: 'Broad household income bracket. Used only as a contextual factor.' },
]

const EMPTY = { student_name: '', student_id: '', ...Object.fromEntries(FIELDS.map((f) => [f.key, ''])) }

export function validate(form) {
  const e = {}
  if (form.student_name.trim().length < 2) e.student_name = 'Enter the student name (at least 2 characters).'
  if (!/^[A-Za-z0-9][A-Za-z0-9_\-./]{0,39}$/.test(form.student_id.trim())) e.student_id = 'Use letters, digits, - _ . / (max 40).'
  for (const f of FIELDS) {
    const v = form[f.key]
    if (v === '' || v === null) { e[f.key] = 'Required'; continue }
    if (f.type === 'number') {
      const n = Number(v)
      if (Number.isNaN(n)) e[f.key] = 'Must be a number'
      else if (n < f.min || n > f.max) e[f.key] = `Must be between ${f.min} and ${f.max}`
    }
  }
  return e
}

export default function Predict() {
  const toast = useToast()
  const [form, setForm] = useState(EMPTY)
  const [errors, setErrors] = useState({})
  const [touched, setTouched] = useState({})
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState(null)
  const [apiError, setApiError] = useState(null)
  const [viewId, setViewId] = useState(null)
  const info = useApi(() => api.modelInfo(), [])
  const history = useApi(() => api.predictions({ limit: 8 }), [])

  const used = new Set(info.data?.features_used || [])
  const seenCats = info.data?.categories_seen_in_training || {}

  const set = (key, value) => {
    const next = { ...form, [key]: value }
    setForm(next)
    if (touched[key]) setErrors(validate(next))
  }
  const blur = (key) => {
    setTouched({ ...touched, [key]: true })
    setErrors(validate(form))
  }

  const submit = async (e) => {
    e.preventDefault()
    const errs = validate(form)
    setErrors(errs)
    setTouched(Object.fromEntries(Object.keys(EMPTY).map((k) => [k, true])))
    if (Object.keys(errs).length) {
      toast.warning('Please fix the highlighted fields')
      return
    }
    setSubmitting(true)
    setApiError(null)
    try {
      const payload = {
        student_name: form.student_name.trim(),
        student_id: form.student_id.trim(),
        ...Object.fromEntries(FIELDS.map((f) => [f.key, f.type === 'number' ? Number(form[f.key]) : form[f.key]])),
      }
      const res = await api.predict(payload)
      setResult(res)
      toast.success(`Prediction: ${res.predicted_result.toUpperCase()}`, `${res.student_name} · ${(res.confidence * 100).toFixed(0)}% confidence`)
      history.reload({ silent: true })
    } catch (err) {
      const msg = errorMessage(err)
      setApiError(msg)
      toast.error('Prediction failed', msg)
    } finally {
      setSubmitting(false)
    }
  }

  const reset = () => {
    setForm(EMPTY); setErrors({}); setTouched({}); setResult(null); setApiError(null)
  }

  const fieldError = (k) => touched[k] && errors[k]

  return (
    <div>
      <PageHeader
        eyebrow="Prediction"
        title="Predict Performance"
        subtitle="Enter a student's academic indicators to predict whether they will PASS or are AT RISK, using the trained model."
      />
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        {/* form */}
        <Card className="xl:col-span-3">
          <CardHeader icon={UserRound} title="Student information" subtitle="All fields are required" />
          <form onSubmit={submit} noValidate className="p-5">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <TextField id="student_name" label="Student Name" placeholder="e.g. Aditi Sharma" value={form.student_name} error={fieldError('student_name')} onChange={(v) => set('student_name', v)} onBlur={() => blur('student_name')} tip="Full name of the student." />
              <TextField id="student_id" label="Student ID" placeholder="e.g. STU-2026-014" value={form.student_id} error={fieldError('student_id')} onChange={(v) => set('student_id', v)} onBlur={() => blur('student_id')} tip="Unique ID. Re-using an ID updates that student's record and tracks their progress over time." />
            </div>
            <div className="my-5 flex items-center gap-3">
              <span className="text-xs font-semibold uppercase tracking-[0.14em] text-muted">Academic indicators</span>
              <span className="h-px flex-1 bg-line" />
            </div>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              {FIELDS.map((f) => {
                const notUsed = info.data?.available && !used.has(f.key)
                const unseen = f.type === 'select' && seenCats[f.key] && form[f.key] && !seenCats[f.key].includes(form[f.key])
                return (
                  <div key={f.key}>
                    <label htmlFor={f.key} className="label">
                      {f.label}
                      <InfoTip text={f.tip} />
                      {notUsed && <Badge tone="neutral" className="ml-auto !px-2 !py-0.5 !text-[10px]">not used by model</Badge>}
                    </label>
                    {f.type === 'select' ? (
                      <select id={f.key} className={cx('input', fieldError(f.key) && 'input-error')} value={form[f.key]} onChange={(e) => set(f.key, e.target.value)} onBlur={() => blur(f.key)}>
                        <option value="">Select…</option>
                        {f.options.map((o) => <option key={o} value={o}>{o}</option>)}
                      </select>
                    ) : (
                      <div className="relative">
                        <input id={f.key} type="number" inputMode="decimal" min={f.min} max={f.max} step={f.step} placeholder={f.placeholder}
                          className={cx('input pr-16', fieldError(f.key) && 'input-error')} value={form[f.key]}
                          onChange={(e) => set(f.key, e.target.value)} onBlur={() => blur(f.key)} aria-invalid={!!fieldError(f.key)} />
                        <span className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 text-xs text-muted">{f.unit}</span>
                      </div>
                    )}
                    {fieldError(f.key) && <p className="mt-1 text-xs text-risk-ink">{errors[f.key]}</p>}
                    {unseen && <p className="mt-1 text-[11px] text-warning-ink">“{form[f.key]}” did not occur in the training data; the model treats it as unknown.</p>}
                  </div>
                )
              })}
            </div>
            {info.data?.features_unavailable?.length > 0 && (
              <p className="mt-4 rounded-xl bg-lavender/60 px-3.5 py-2.5 text-xs leading-relaxed text-ink-2">
                <b>Note:</b> the current model was trained on <i>{info.data.data_source}</i>, which does not contain {info.data.features_unavailable.length} of these fields.
                They are saved with the student record but do not influence this model's prediction.
              </p>
            )}
            <div className="mt-6 flex flex-col-reverse gap-2 sm:flex-row sm:justify-end">
              <button type="button" className="btn-secondary" onClick={reset} disabled={submitting}><RotateCcw size={15} /> Clear form</button>
              <button type="submit" className="btn-primary" disabled={submitting || info.data?.loaded === false}>
                {submitting ? <Spinner size={16} className="!text-white" /> : <Wand2 size={16} />}
                {submitting ? 'Predicting…' : 'Predict Performance'}
              </button>
            </div>
          </form>
        </Card>

        {/* result */}
        <Card className="xl:col-span-2">
          <CardHeader icon={BrainCircuit} title="Prediction result" subtitle="Calibrated model output" />
          <div className="p-5">
            {submitting ? (
              <div className="flex flex-col items-center py-16 text-center">
                <span className="relative grid h-16 w-16 place-items-center">
                  <span className="absolute inset-0 animate-ping rounded-full bg-primary/20" />
                  <span className="relative grid h-14 w-14 place-items-center rounded-full bg-lavender text-primary"><Sparkles size={24} /></span>
                </span>
                <p className="mt-5 text-sm font-semibold text-ink">Running the model…</p>
                <p className="text-xs text-muted">Computing probability and feature contributions</p>
              </div>
            ) : apiError ? (
              <div className="rounded-2xl border border-risk/30 bg-risk-soft p-5 text-sm text-risk-ink" role="alert">
                <p className="flex items-center gap-2 font-semibold"><AlertCircle size={17} /> Prediction failed</p>
                <p className="mt-1 text-xs">{apiError}</p>
              </div>
            ) : result ? (
              <PredictionResult result={result} />
            ) : info.data && info.data.loaded === false ? (
              <EmptyState icon={AlertCircle} title="No model available" description="Train and register a model on the MLOps Pipeline page, then return here." />
            ) : (
              <div className="flex flex-col items-center rounded-2xl border-2 border-dashed border-lavender-2 px-6 py-14 text-center">
                <span className="grid h-16 w-16 place-items-center rounded-2xl bg-gradient-to-br from-primary to-secondary text-white shadow-[0_10px_30px_rgba(101,72,223,0.35)]"><Wand2 size={28} /></span>
                <p className="mt-5 text-base font-semibold text-ink">Ready to predict</p>
                <p className="mt-1 max-w-xs text-xs leading-relaxed text-muted">
                  Fill in the student details and click <b>Predict Performance</b>. You will see the result, confidence, risk level, contributing features and suggested actions.
                </p>
                {info.data?.model_name && <p className="mt-4 text-[11px] text-muted">Model: {info.data.model_name}{info.data.registry ? ` · v${info.data.registry.version}` : ''}</p>}
              </div>
            )}
          </div>
        </Card>
      </div>

      {/* history */}
      <Card className="mt-6">
        <CardHeader icon={History} title="Prediction history" subtitle={history.data ? `${history.data.total} predictions saved` : 'Most recent predictions'} />
        {history.loading && !history.data ? (
          <LoadingBlock />
        ) : history.error ? (
          <ErrorState message={history.error} onRetry={history.reload} />
        ) : !history.data.items.length ? (
          <EmptyState compact icon={History} title="No predictions yet" description="Your predictions are saved automatically and listed here." />
        ) : (
          <div className="overflow-x-auto pt-3">
            <table className="w-full min-w-[640px]">
              <thead className="border-y border-line bg-canvas/70">
                <tr><th className="table-th">Student</th><th className="table-th">Date</th><th className="table-th">Predicted outcome</th><th className="table-th">Confidence</th><th className="table-th text-right">Action</th></tr>
              </thead>
              <tbody className="divide-y divide-line">
                {history.data.items.map((p) => (
                  <tr key={p.id} className="hover:bg-canvas/60">
                    <td className="table-td"><p className="font-medium text-ink">{p.student_name}</p><p className="font-mono text-[11px] text-muted">{p.student_id}</p></td>
                    <td className="table-td text-xs">{dateTime(p.created_at)}</td>
                    <td className="table-td"><ResultBadge result={p.predicted_result} /></td>
                    <td className="table-td font-semibold text-ink">{(p.confidence * 100).toFixed(1)}%</td>
                    <td className="table-td text-right"><button className="btn-ghost !px-2.5 !py-1.5 text-xs" onClick={() => setViewId(p.id)}><Eye size={14} /> View details</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      <PredictionDetail predictionId={viewId} onClose={() => setViewId(null)} />
    </div>
  )
}

function TextField({ id, label, value, onChange, onBlur, error, placeholder, tip }) {
  return (
    <div>
      <label htmlFor={id} className="label">{label} <InfoTip text={tip} /></label>
      <input id={id} className={cx('input', error && 'input-error')} value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} onBlur={onBlur} aria-invalid={!!error} />
      {error && <p className="mt-1 text-xs text-risk-ink">{error}</p>}
    </div>
  )
}
