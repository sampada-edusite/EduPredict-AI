import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, ReferenceLine } from 'recharts'
import { BarChart3, Grid3x3, Scale, Table2, Target } from 'lucide-react'
import { api } from '../lib/api'
import { useApi } from '../lib/hooks'
import { ANIMATE, CHART, pct } from '../lib/format'
import { Card, CardHeader, ChartTooltip, EmptyState, ErrorState, LoadingBlock, PageHeader, cx } from '../components/ui'
import { AttendanceScatter, ChartCard, FeatureImportanceBar, MonthlyLine, PassRiskBar, PerformanceDonut } from '../components/charts'

function MetricTile({ label, value, hint }) {
  return (
    <div className="rounded-2xl border border-line p-4">
      <p className="text-xs text-muted">{label}</p>
      <p className="mt-1 text-2xl font-bold text-ink">{value}</p>
      {hint && <p className="mt-1 text-[11px] text-muted">{hint}</p>}
    </div>
  )
}

function ConfusionMatrix({ cm }) {
  const max = Math.max(...cm.matrix.flat())
  const cells = [
    { r: 0, c: 0, label: 'True Pass', ok: true }, { r: 0, c: 1, label: 'False alarm', ok: false },
    { r: 1, c: 0, label: 'Missed risk', ok: false }, { r: 1, c: 1, label: 'Caught risk', ok: true },
  ]
  return (
    <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-sm">
      <span />
      {cm.labels.map((l) => <span key={l} className="text-center text-xs font-semibold text-muted">Predicted {l}</span>)}
      {cm.labels.map((rowLabel, r) => (
        <div key={rowLabel} className="contents">
          <span className="flex items-center pr-2 text-xs font-semibold text-muted">Actual {rowLabel}</span>
          {cells.filter((c) => c.r === r).map((c) => {
            const v = cm.matrix[c.r][c.c]
            return (
              <div key={c.c} className={cx('rounded-xl p-4 text-center', c.ok ? 'text-white' : 'text-ink')}
                style={{ background: c.ok ? `rgba(101,72,223,${0.35 + 0.65 * (v / max)})` : `rgba(233,107,133,${0.12 + 0.4 * (v / max)})` }}>
                <p className="text-2xl font-bold">{v}</p>
                <p className={cx('text-[11px]', c.ok ? 'text-white/85' : 'text-ink-2')}>{c.label}</p>
              </div>
            )
          })}
        </div>
      ))}
    </div>
  )
}

export default function Analytics() {
  const analytics = useApi(() => api.analytics(), [])
  const metrics = useApi(() => api.modelMetrics(), [])
  const m = metrics.data
  const charts = analytics.data?.charts

  return (
    <div>
      <PageHeader eyebrow="Insights" title="Analytics" subtitle="Cohort analytics from recorded predictions and the model's held-out evaluation." />

      <h2 className="mb-3 text-lg font-semibold">Model evaluation</h2>
      {metrics.error ? <Card><ErrorState message={metrics.error} onRetry={metrics.reload} /></Card> : metrics.loading ? <Card><LoadingBlock /></Card> : !m.available ? (
        <Card><EmptyState icon={Target} title="Model not evaluated" description={m.message} /></Card>
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
          <Card className="xl:col-span-2">
            <CardHeader icon={Target} title={`${m.model_name} – test-set metrics`} subtitle={`${m.final_model.test_rows} held-out students · positive class = At Risk`} />
            <div className="grid grid-cols-2 gap-3 p-5 md:grid-cols-3">
              <MetricTile label="Accuracy" value={pct(m.summary.accuracy)} hint={`Majority-class baseline ${pct(m.final_model.baseline_majority_class_accuracy)}`} />
              <MetricTile label="Precision (At Risk)" value={pct(m.summary.precision)} hint="Of students flagged, share truly at risk" />
              <MetricTile label="Recall (At Risk)" value={pct(m.summary.recall)} hint="Of at-risk students, share caught" />
              <MetricTile label="F1 score" value={pct(m.summary.f1)} hint="Harmonic mean of precision & recall" />
              <MetricTile label="ROC-AUC" value={m.summary.roc_auc.toFixed(3)} hint="Ranking quality (0.5 = random)" />
              <MetricTile label="Brier score" value={m.summary.brier_score.toFixed(3)} hint="Probability error (lower is better)" />
            </div>
            <div className="space-y-1 border-t border-line px-5 py-3 text-[11px] leading-relaxed text-muted">
              {m.decision_threshold != null && (
                <p>
                  <b className="text-ink-2">Decision cut-off {pct(m.decision_threshold)}</b>: chosen on out-of-fold predictions of the training split (not the test split).
                  {m.at_default_threshold_0_5 && ` With the default 50% cut-off the same model would score accuracy ${pct(m.at_default_threshold_0_5.accuracy)}, recall ${pct(m.at_default_threshold_0_5.recall)}, F1 ${pct(m.at_default_threshold_0_5.f1)}.`}
                </p>
              )}
              {m.cv_scheme && <p><b className="text-ink-2">Validation:</b> {m.cv_scheme}.</p>}
              {Object.entries(m.features_excluded || {}).map(([f, why]) => (
                <p key={f}><b className="text-ink-2">Excluded by feature selection: {f.replaceAll('_', ' ')}</b>: {why}</p>
              ))}
              {m.features_unavailable?.length > 0 && <p><b className="text-ink-2">Not in the training data:</b> {m.features_unavailable.join(', ').replaceAll('_', ' ')}.</p>}
            </div>
          </Card>
          <Card>
            <CardHeader icon={Grid3x3} title="Confusion matrix" subtitle="Rows = actual, columns = predicted" />
            <div className="p-5"><ConfusionMatrix cm={m.final_model.confusion_matrix} /></div>
          </Card>
          <Card className="xl:col-span-2">
            <CardHeader icon={Scale} title="Algorithm comparison" subtitle={`Selection by ${m.selection_metric}; test scores shown for reference only`} />
            <div className="overflow-x-auto p-2">
              <table className="w-full min-w-[720px]">
                <thead><tr className="border-b border-line">{['Model', 'CV ROC-AUC', 'CV F1', 'Test accuracy', 'Test precision', 'Test recall', 'Test F1', 'Test ROC-AUC'].map((h) => <th key={h} className="table-th">{h}</th>)}</tr></thead>
                <tbody className="divide-y divide-line">
                  {Object.entries(m.candidates).map(([k, c]) => (
                    <tr key={k} className={c.selected ? 'bg-lavender/50' : ''}>
                      <td className="table-td font-medium text-ink">{c.display_name} {c.selected && <span className="ml-1 rounded-full bg-primary px-2 py-0.5 text-[10px] font-semibold text-white">selected</span>}</td>
                      <td className="table-td">{c.cv.roc_auc.mean.toFixed(3)} <span className="text-[11px] text-muted">± {c.cv.roc_auc.std.toFixed(3)}</span></td>
                      <td className="table-td">{pct(c.cv.f1.mean)} <span className="text-[11px] text-muted">± {(c.cv.f1.std * 100).toFixed(1)}</span></td>
                      <td className="table-td">{pct(c.test.accuracy)}</td>
                      <td className="table-td">{pct(c.test.precision)}</td>
                      <td className="table-td">{pct(c.test.recall)}</td>
                      <td className="table-td">{pct(c.test.f1)}</td>
                      <td className="table-td">{c.test.roc_auc.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="px-5 pb-4 text-[11px] text-muted">Candidate test scores are from the uncalibrated candidates; the served model is the selected candidate wrapped in probability calibration.</p>
          </Card>
          <ChartCard title="Calibration curve" subtitle="Predicted vs observed At-Risk rate (test split)" icon={Target}>
            <div className="h-60">
              <ResponsiveContainer>
                <LineChart data={m.calibration_curve} margin={{ top: 10, right: 12, left: -16, bottom: 0 }}>
                  <CartesianGrid stroke={CHART.grid} />
                  <XAxis type="number" dataKey="mean_predicted" domain={[0, 1]} stroke={CHART.axis} fontSize={11} tickLine={false} />
                  <YAxis type="number" domain={[0, 1]} stroke={CHART.axis} fontSize={11} tickLine={false} />
                  <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#C3B5FA" strokeDasharray="4 4" />
                  <Tooltip content={<ChartTooltip labelFormatter={(_, p) => `bin ${p?.[0]?.payload.bin} · n=${p?.[0]?.payload.count}`} formatter={(v) => v.toFixed(2)} />} />
                  <Line isAnimationActive={ANIMATE} dataKey="observed_rate" name="Observed rate" stroke={CHART.primary} strokeWidth={2} dot={{ r: 4, fill: '#fff', strokeWidth: 2 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="text-[11px] text-muted">Dashed diagonal = perfect calibration.</p>
          </ChartCard>
        </div>
      )}

      <h2 className="mb-3 mt-8 text-lg font-semibold">Cohort analytics</h2>
      {analytics.error ? <Card><ErrorState message={analytics.error} onRetry={analytics.reload} /></Card> : analytics.loading ? <Card><LoadingBlock /></Card> : (
        <>
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <PerformanceDonut data={charts.performance_distribution} />
            <PassRiskBar data={charts.pass_vs_risk_by_attendance} />
            <MonthlyLine data={charts.monthly_performance} />
            <AttendanceScatter data={charts.attendance_vs_performance} />
            <FeatureImportanceBar data={charts.feature_importance} method={m?.importance_method} />
            <Card>
              <CardHeader icon={Table2} title="Monthly summary (table view)" subtitle="Same data as the monthly chart" />
              {charts.monthly_performance.length ? (
                <div className="overflow-x-auto p-2">
                  <table className="w-full">
                    <thead><tr className="border-b border-line">{['Month', 'Predictions', 'Pass', 'At Risk', 'Pass rate', 'Avg. marks', 'Avg. attendance'].map((h) => <th key={h} className="table-th">{h}</th>)}</tr></thead>
                    <tbody className="divide-y divide-line">
                      {charts.monthly_performance.map((r) => (
                        <tr key={r.month}><td className="table-td font-medium text-ink">{r.month}</td><td className="table-td">{r.predictions}</td><td className="table-td">{r.pass}</td><td className="table-td">{r.at_risk}</td><td className="table-td">{r.pass_rate}%</td><td className="table-td">{r.avg_previous_marks ?? '—'}%</td><td className="table-td">{r.avg_attendance ?? '—'}%</td></tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <EmptyState compact icon={BarChart3} title="No monthly data yet" />}
            </Card>
          </div>
        </>
      )}
    </div>
  )
}
