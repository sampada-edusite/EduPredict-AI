import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ErrorBar, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Boxes, ExternalLink, FlaskConical, GitCommitHorizontal, RefreshCw, Tag, Trophy } from 'lucide-react'
import { api } from '../lib/api'
import { useApi } from '../lib/hooks'
import { ANIMATE, CHART, dateTime, pct } from '../lib/format'
import { Badge, Card, CardHeader, ChartTooltip, EmptyState, ErrorState, LoadingBlock, PageHeader, cx } from '../components/ui'
import { ChartCard } from '../components/charts'

const METRICS = [['cv_f1', 'CV F1'], ['cv_accuracy', 'CV acc.'], ['cv_recall', 'CV recall'], ['cv_roc_auc', 'CV AUC'], ['test_f1', 'Test F1'], ['test_accuracy', 'Test acc.']]

export default function Experiments() {
  const { data, error, loading, reload } = useApi(() => api.experiments(), [])
  const [selected, setSelected] = useState(0)
  const sessions = data?.training_sessions || []
  const session = sessions[selected]
  const chartData = (session?.children || []).map((c) => ({
    name: c.model_family || c.run_name, f1: +(c.metrics.cv_f1 ?? 0).toFixed(3), err: +(c.metrics.cv_f1_std ?? 0).toFixed(3),
  })).sort((a, b) => b.f1 - a.f1)

  return (
    <div>
      <PageHeader
        eyebrow="MLflow"
        title="ML Experiments"
        subtitle="Every training run is tracked in MLflow: parameters, cross-validation and test metrics, model artifacts and registered versions."
        actions={<>
          <button className="btn-secondary" onClick={() => reload()}><RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh</button>
          {data?.ui_url && !data.snapshot && <a className="btn-primary" href={data.ui_url} target="_blank" rel="noreferrer"><ExternalLink size={15} /> Open MLflow UI</a>}
        </>}
      />
      {error ? <Card><ErrorState message={error} onRetry={reload} /></Card> : loading && !data ? <Card><LoadingBlock rows={6} /></Card> : !data.available ? (
        <Card><EmptyState icon={FlaskConical} title="No MLflow experiment yet" description={data.message || data.error || 'Run the pipeline to log the first experiment.'} /></Card>
      ) : (
        <>
          {data.snapshot && <p className="mb-4 rounded-xl border border-line bg-lavender/50 px-4 py-2.5 text-xs text-ink-2" role="note">{data.message}</p>}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Card className="p-5"><p className="text-xs text-muted">Experiment</p><p className="mt-1 truncate font-semibold">{data.experiment_name}</p><p className="mt-1 truncate font-mono text-[11px] text-muted">{data.tracking_uri}</p></Card>
            <Card className="p-5"><p className="text-xs text-muted">Training sessions / total runs</p><p className="mt-1 text-2xl font-bold">{sessions.length} <span className="text-base font-medium text-muted">/ {data.runs.length}</span></p></Card>
            <Card className="p-5"><p className="text-xs text-muted">Registered model</p><p className="mt-1 truncate font-semibold">{data.registered_model_name}</p><p className="text-xs text-muted">{data.model_versions.length} version(s){data.model_versions.find((v) => v.alias) && ` · champion = v${data.model_versions.find((v) => v.alias === 'champion')?.version}`}</p></Card>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-4 xl:grid-cols-3">
            <Card className="xl:col-span-1">
              <CardHeader icon={GitCommitHorizontal} title="Training sessions" subtitle="Parent runs (newest first)" />
              <ul className="max-h-[420px] space-y-1 overflow-y-auto p-3">
                {sessions.map((s, i) => (
                  <li key={s.run_id}>
                    <button onClick={() => setSelected(i)} className={cx('w-full rounded-xl px-3 py-2.5 text-left transition-colors', i === selected ? 'bg-lavender' : 'hover:bg-canvas')}>
                      <div className="flex items-center gap-2">
                        <span className={cx('h-2 w-2 rounded-full', s.status === 'FINISHED' ? 'bg-success' : s.status === 'FAILED' ? 'bg-risk' : 'bg-warning')} />
                        <span className="truncate text-sm font-medium">{s.run_name}</span>
                      </div>
                      <p className="mt-0.5 pl-4 text-[11px] text-muted">{dateTime(s.start_time)} · best: {s.best_model || '—'}{s.metrics.test_f1 != null && ` · test F1 ${pct(s.metrics.test_f1)}`}</p>
                    </button>
                  </li>
                ))}
              </ul>
            </Card>
            <ChartCard className="xl:col-span-2" title="Candidate comparison" subtitle={session ? `${session.run_name} · cross-validated F1 (At Risk) ± 1 std` : ''} icon={Trophy}>
              {chartData.length ? (
                <div className="h-72">
                  <ResponsiveContainer>
                    <BarChart data={chartData} margin={{ top: 22, right: 12, left: -16, bottom: 0 }}>
                      <CartesianGrid stroke={CHART.grid} vertical={false} />
                      <XAxis dataKey="name" stroke={CHART.axis} fontSize={11} tickLine={false} axisLine={false} />
                      <YAxis domain={[0, 1]} stroke={CHART.axis} fontSize={11} tickLine={false} axisLine={false} />
                      <Tooltip cursor={{ fill: '#F4F1FF' }} content={<ChartTooltip formatter={(v, p) => `${v} ± ${p.payload.err}`} />} />
                      <Bar isAnimationActive={ANIMATE} dataKey="f1" name="CV F1" fill={CHART.primary} radius={[4, 4, 0, 0]} maxBarSize={56}>
                        <ErrorBar dataKey="err" width={8} stroke="#17203B" strokeOpacity={0.5} />
                        <LabelList dataKey="f1" position="top" offset={12} fontSize={11} fill="#4A5372" />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : <EmptyState compact title="No candidate runs in this session" />}
            </ChartCard>
          </div>

          {session && (
            <Card className="mt-6">
              <CardHeader icon={Boxes} title="Runs in this session" subtitle="Nested MLflow runs – one per algorithm" />
              <div className="overflow-x-auto p-2">
                <table className="w-full min-w-[900px]">
                  <thead><tr className="border-b border-line"><th className="table-th">Run</th><th className="table-th">Best parameters</th>{METRICS.map(([, l]) => <th key={l} className="table-th">{l}</th>)}</tr></thead>
                  <tbody className="divide-y divide-line">
                    {session.children.map((c) => (
                      <tr key={c.run_id} className={c.model_family === session.best_model ? 'bg-lavender/50' : ''}>
                        <td className="table-td"><p className="font-medium text-ink">{c.run_name}</p><p className="font-mono text-[10px] text-muted">{c.run_id.slice(0, 12)}</p></td>
                        <td className="table-td text-xs">{Object.entries(c.params).filter(([k]) => k !== 'scaled_features').map(([k, v]) => `${k}=${v}`).join(', ')}</td>
                        {METRICS.map(([k]) => <td key={k} className="table-td">{c.metrics[k] != null ? c.metrics[k].toFixed(3) : '—'}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="px-5 pb-4 text-[11px] text-muted">Selection uses CV metrics on the training split only. Session parameters: {Object.entries(session.params).filter(([k]) => k !== 'features').map(([k, v]) => `${k}=${v}`).join(' · ')}</p>
            </Card>
          )}

          <Card className="mt-6">
            <CardHeader icon={Tag} title="Model registry" subtitle={`Versions of “${data.registered_model_name}”`} />
            {!data.model_versions.length ? <EmptyState compact icon={Tag} title="No registered versions yet" /> : (
              <div className="overflow-x-auto p-2">
                <table className="w-full min-w-[720px]">
                  <thead><tr className="border-b border-line">{['Version', 'Alias', 'Model', 'Test F1', 'Test accuracy', 'Data source', 'Registered', 'Run'].map((h) => <th key={h} className="table-th">{h}</th>)}</tr></thead>
                  <tbody className="divide-y divide-line">
                    {data.model_versions.map((v) => (
                      <tr key={v.version}>
                        <td className="table-td font-semibold text-ink">v{v.version}</td>
                        <td className="table-td">{v.alias ? <Badge tone="primary" icon={Trophy}>{v.alias}</Badge> : <span className="text-muted">—</span>}</td>
                        <td className="table-td">{v.tags.model_family || '—'}</td>
                        <td className="table-td">{v.tags.test_f1 ? pct(+v.tags.test_f1) : '—'}</td>
                        <td className="table-td">{v.tags.test_accuracy ? pct(+v.tags.test_accuracy) : '—'}</td>
                        <td className="table-td">{v.tags.data_source || '—'}</td>
                        <td className="table-td text-xs">{dateTime(v.created_at)}</td>
                        <td className="table-td font-mono text-[11px]">{v.run_id?.slice(0, 10)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </>
      )}
    </div>
  )
}
