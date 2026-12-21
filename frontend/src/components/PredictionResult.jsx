import { ArrowDownRight, ArrowUpRight, CheckCircle2, Lightbulb, Minus, ShieldAlert } from 'lucide-react'
import { Badge, cx } from './ui'

function Gauge({ value, pass }) {
  // semicircle gauge for the probability of the predicted class
  const r = 70
  const c = Math.PI * r
  const color = pass ? '#20A58A' : '#E96B85'
  return (
    <svg viewBox="0 0 180 104" className="w-48" role="img" aria-label={`Confidence ${(value * 100).toFixed(0)} percent`}>
      <path d="M20 94 A70 70 0 0 1 160 94" fill="none" stroke="#EFEBFF" strokeWidth="14" strokeLinecap="round" />
      <path
        d="M20 94 A70 70 0 0 1 160 94"
        fill="none"
        stroke={color}
        strokeWidth="14"
        strokeLinecap="round"
        strokeDasharray={c}
        strokeDashoffset={c * (1 - value)}
        style={{ transition: 'stroke-dashoffset 0.8s cubic-bezier(.2,.8,.2,1)' }}
      />
      <text x="90" y="80" textAnchor="middle" className="fill-ink" fontSize="26" fontWeight="700">{(value * 100).toFixed(0)}%</text>
      <text x="90" y="98" textAnchor="middle" fill="#7C849E" fontSize="10">confidence</text>
    </svg>
  )
}

export function ContributionList({ items }) {
  const max = Math.max(0.01, ...items.map((i) => Math.abs(i.effect_on_risk)))
  return (
    <ul className="space-y-2.5">
      {items.map((c) => {
        const up = c.direction === 'increases risk'
        const down = c.direction === 'decreases risk'
        const Icon = up ? ArrowUpRight : down ? ArrowDownRight : Minus
        return (
          <li key={c.feature} className="rounded-xl border border-line p-3">
            <div className="flex items-center gap-2 text-sm">
              <Icon size={16} className={up ? 'text-risk-ink' : down ? 'text-success' : 'text-muted'} />
              <span className="font-medium text-ink">{c.label}</span>
              <span className="text-xs text-muted">= {c.value ?? 'missing'}</span>
              <span className={cx('ml-auto text-xs font-semibold', up ? 'text-risk-ink' : down ? 'text-success' : 'text-muted')}>
                {c.effect_on_risk > 0 ? '+' : ''}{(c.effect_on_risk * 100).toFixed(1)} pts
              </span>
            </div>
            <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-lavender">
              <div className={cx('h-full rounded-full', up ? 'bg-risk' : down ? 'bg-success' : 'bg-muted/40')} style={{ width: `${(Math.abs(c.effect_on_risk) / max) * 100}%` }} />
            </div>
            <p className="mt-1.5 text-[11px] text-muted">{c.direction} vs. typical training value ({String(c.reference_value)})</p>
          </li>
        )
      })}
    </ul>
  )
}

export function RecommendationList({ items }) {
  const tone = { high: 'risk', medium: 'warning', low: 'success' }
  return (
    <ul className="space-y-2.5">
      {items.map((r) => (
        <li key={r.title} className="flex gap-3 rounded-xl border border-line p-3">
          <Lightbulb size={17} className="mt-0.5 shrink-0 text-primary" />
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-sm font-medium text-ink">{r.title}</p>
              <Badge tone={tone[r.priority]}>{r.priority}</Badge>
            </div>
            <p className="mt-0.5 text-xs leading-relaxed text-muted">{r.detail}</p>
          </div>
        </li>
      ))}
    </ul>
  )
}

export default function PredictionResult({ result }) {
  const pass = result.predicted_result === 'Pass'
  const riskTone = { Low: 'success', Moderate: 'warning', High: 'risk' }[result.risk_level]
  return (
    <div className="space-y-5 animate-slide-up">
      <div className={cx('relative overflow-hidden rounded-2xl p-5', pass ? 'bg-success-soft' : 'bg-risk-soft')}>
        <div className="flex flex-col items-center gap-4 sm:flex-row sm:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-ink-2">Predicted result</p>
            <div className={cx('mt-2 flex items-center gap-2 text-3xl font-extrabold tracking-tight', pass ? 'text-success' : 'text-risk-ink')}>
              {pass ? <CheckCircle2 size={30} /> : <ShieldAlert size={30} />}
              {pass ? 'PASS' : 'AT RISK'}
            </div>
            <p className="mt-1 text-sm text-ink-2">{result.student_name} · {result.student_id}</p>
            <div className="mt-3 flex flex-wrap gap-2">
              <Badge tone={riskTone}>{result.risk_level} risk</Badge>
              <Badge tone="neutral">P(At Risk) {(result.probability_at_risk * 100).toFixed(1)}%</Badge>
            </div>
          </div>
          <Gauge value={result.confidence} pass={pass} />
        </div>
        <div className="mt-4">
          <div className="flex justify-between text-[11px] font-medium text-ink-2">
            <span>Low risk</span><span>Moderate</span><span>High risk</span>
          </div>
          <div className="relative mt-1 h-2.5 rounded-full bg-gradient-to-r from-success via-warning to-risk">
            {result.decision_threshold != null && (
              <span
                className="absolute -top-1 h-[18px] w-0.5 -translate-x-1/2 rounded bg-ink/60"
                style={{ left: `${result.decision_threshold * 100}%` }}
                title={`Decision cut-off: At Risk when P(At Risk) ≥ ${(result.decision_threshold * 100).toFixed(0)}%`}
              />
            )}
            <span
              className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-[3px] border-white bg-ink shadow"
              style={{ left: `${result.probability_at_risk * 100}%`, transition: 'left .8s cubic-bezier(.2,.8,.2,1)' }}
              aria-label={`At-risk probability ${(result.probability_at_risk * 100).toFixed(0)}%`}
            />
          </div>
        </div>
        {result.decision_threshold != null && (
          <p className="mt-2 text-[11px] text-ink-2">
            Marker = decision cut-off: the student is flagged <b>At Risk</b> when P(At Risk) ≥ {(result.decision_threshold * 100).toFixed(0)}%
            (tuned on training data).
          </p>
        )}
        <p className="mt-1 text-[11px] text-ink-2/80">{result.probability_note} · {result.model_name} v{result.model_version ?? 'local'} · {result.latency_ms} ms</p>
      </div>

      {result.inputs_outside_training_range?.length > 0 && (
        <div className="rounded-xl border border-warning/40 bg-warning-soft p-3 text-xs leading-relaxed text-ink-2" role="note">
          <b>Outside the training data range:</b>{' '}
          {result.inputs_outside_training_range.map((x) => `${x.label} = ${x.value} (trained on ${x.training_min}–${x.training_max})`).join('; ')}.
          The model treats these as the nearest value it was trained on, so read this prediction with extra care.
        </div>
      )}

      <div>
        <h4 className="mb-2.5 text-sm font-semibold text-ink">Important contributing features</h4>
        <ContributionList items={result.contributions} />
        {result.features_ignored?.length > 0 && (
          <p className="mt-2 text-[11px] leading-relaxed text-muted">
            Not used by the current model (absent from its training data, or excluded during feature selection; see Analytics):{' '}
            {result.features_ignored.join(', ').replaceAll('_', ' ')}.
          </p>
        )}
      </div>

      <div>
        <h4 className="mb-2.5 text-sm font-semibold text-ink">Suggested academic improvement actions</h4>
        <RecommendationList items={result.recommendations} />
        <p className="mt-2 text-[11px] text-muted">Suggestions are rule-based guidance from the entered values, not a model output.</p>
      </div>
    </div>
  )
}
