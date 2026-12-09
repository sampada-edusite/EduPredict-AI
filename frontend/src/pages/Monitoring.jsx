import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Activity, AlertTriangle, CheckCircle2, CircleHelp, Gauge, RefreshCw, Server, Timer, Waves } from 'lucide-react'
import { api, errorMessage } from '../lib/api'
import { useApi } from '../lib/hooks'
import { ANIMATE, CHART, dateTime, pct } from '../lib/format'
import { Badge, Card, CardHeader, ChartTooltip, EmptyState, ErrorState, LoadingBlock, PageHeader } from '../components/ui'
import { ChartCard } from '../components/charts'
import { StatCard } from './Dashboard'
import { useToast } from '../components/Toast'
import { useState } from 'react'

function DriftBadge({ status }) {
  if (status === 'stable') return <Badge tone="success" icon={CheckCircle2}>Stable</Badge>
  if (status === 'moderate shift') return <Badge tone="warning" icon={AlertTriangle}>Moderate shift</Badge>
  if (status === 'significant shift') return <Badge tone="risk" icon={AlertTriangle}>Significant shift</Badge>
  return <Badge tone="neutral" icon={CircleHelp}>Insufficient data</Badge>
}

export default function Monitoring() {
  const toast = useToast()
  const { data, error, loading, reload } = useApi(() => api.monitoring(), [], { interval: 30000 })
  const [reloading, setReloading] = useState(false)

  const reloadModel = async () => {
    setReloading(true)
    try {
      const r = await api.reloadModel()
      toast.success('Model reloaded', r.loaded_from)
      reload()
    } catch (err) {
      toast.error('Reload failed', errorMessage(err))
    } finally {
      setReloading(false)
    }
  }

  return (
    <div>
      <PageHeader
        eyebrow="Operations"
        title="Model Monitoring"
        subtitle="Live view of the served model: prediction volume, latency, confidence and input drift against the training distribution."
        actions={<>
          <button className="btn-secondary" onClick={() => reload()}><RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh</button>
          <button className="btn-primary" onClick={reloadModel} disabled={reloading}><Server size={15} /> {reloading ? 'Reloading…' : 'Reload model'}</button>
        </>}
      />
      {error ? <Card><ErrorState message={error} onRetry={reload} /></Card> : loading && !data ? <Card><LoadingBlock rows={6} /></Card> : (
        <>
          <Card className="mb-6 flex flex-col gap-3 p-5 md:flex-row md:items-center">
            <span className={`grid h-11 w-11 place-items-center rounded-xl ${data.model_ready ? 'bg-success-soft text-success' : 'bg-risk-soft text-risk-ink'}`}><Server size={20} /></span>
            <div className="min-w-0 flex-1">
              <p className="font-semibold">{data.model_ready ? `${data.model_name} · version ${data.model_version ?? 'local'}` : 'No model served'}</p>
              <p className="truncate text-xs text-muted">{data.loaded_from || 'Run the pipeline to train and register a model.'}</p>
            </div>
            {data.loaded_at && <p className="text-xs text-muted">Loaded {dateTime(data.loaded_at)}</p>}
          </Card>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard icon={Activity} label="Total predictions" value={data.total_predictions} description="All predictions served & stored" />
            <StatCard icon={Timer} label="Latency p50 / p95" value={data.latency ? `${data.latency.p50_ms} / ${data.latency.p95_ms} ms` : '—'} description="Model inference incl. explanation (recent window)" />
            <StatCard icon={Gauge} label="Mean confidence" value={data.confidence ? pct(data.confidence.mean) : '—'} description={data.confidence ? `${pct(data.confidence.low_confidence_share)} of predictions below 60% confidence` : 'No predictions yet'} tone="success" />
            <StatCard icon={Waves} label="At-risk rate (recent vs training)" value={data.class_mix ? `${pct(data.class_mix.recent_at_risk_rate)}` : '—'} description={data.class_mix ? `Training data: ${pct(data.class_mix.training_at_risk_rate)} · window ${data.class_mix.window}` : 'No predictions yet'} tone="risk" />
          </div>

          <div className="mt-6 grid grid-cols-1 gap-4 xl:grid-cols-2">
            <ChartCard title="Daily prediction volume" subtitle="Predictions served per day" icon={Activity}>
              {data.daily.length ? (
                <div className="h-64">
                  <ResponsiveContainer>
                    <BarChart data={data.daily} margin={{ top: 10, right: 8, left: -18, bottom: 0 }}>
                      <CartesianGrid stroke={CHART.grid} vertical={false} />
                      <XAxis dataKey="day" stroke={CHART.axis} fontSize={11} tickLine={false} axisLine={false} />
                      <YAxis allowDecimals={false} stroke={CHART.axis} fontSize={11} tickLine={false} axisLine={false} />
                      <Tooltip cursor={{ fill: '#F4F1FF' }} content={<ChartTooltip />} />
                      <Bar isAnimationActive={ANIMATE} dataKey="predictions" name="Predictions" fill={CHART.primary} radius={[4, 4, 0, 0]} maxBarSize={40} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : <EmptyState compact icon={Activity} title="No predictions served yet" />}
            </ChartCard>
            <Card>
              <CardHeader icon={Waves} title="Input drift (PSI)" subtitle={`Recent inputs vs training distribution · needs ≥ ${data.min_samples_for_drift} values per feature`} />
              {!data.drift.length ? <EmptyState compact icon={Waves} title="No drift data yet" description="Drift is computed once predictions are recorded." /> : (
                <div className="overflow-x-auto p-2">
                  <table className="w-full">
                    <thead><tr className="border-b border-line">{['Feature', 'n', 'PSI', 'Train → recent', 'Status'].map((h) => <th key={h} className="table-th">{h}</th>)}</tr></thead>
                    <tbody className="divide-y divide-line">
                      {data.drift.map((d) => (
                        <tr key={d.feature}>
                          <td className="table-td font-medium text-ink">{d.label}</td>
                          <td className="table-td">{d.n}</td>
                          <td className="table-td">{d.psi ?? '—'}</td>
                          <td className="table-td text-xs">{d.training_mean != null ? `${d.training_mean} → ${d.recent_mean}` : d.recent_distribution ? 'category mix' : '—'}</td>
                          <td className="table-td"><DriftBadge status={d.status} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="px-3 pb-2 pt-3 text-[11px] text-muted">PSI &lt; 0.1 stable · 0.1–0.25 moderate · &gt; 0.25 significant. Population Stability Index over training-decile bins.</p>
                </div>
              )}
            </Card>
          </div>
        </>
      )}
    </div>
  )
}
