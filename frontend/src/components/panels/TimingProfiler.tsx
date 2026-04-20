import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { useStore } from '../../store'

export default function TimingProfiler() {
  const svgRef = useRef<SVGSVGElement>(null)
  const { currentSnapshot, snapshots } = useStore()

  useEffect(() => {
    if (!svgRef.current || !currentSnapshot) return

    const layers = currentSnapshot.layers
    if (layers.length === 0) return

    // Build timing data — attn + mlp per layer
    const data = layers.map((ls) => ({
      layer: ls.layer_idx,
      attn: ls.attn_time_ms,
      mlp: ls.mlp_time_ms,
      total: ls.total_time_ms,
    }))

    const W = svgRef.current.parentElement?.clientWidth ?? 500
    const H = 200
    const margin = { top: 16, right: 16, bottom: 32, left: 48 }
    const innerW = W - margin.left - margin.right
    const innerH = H - margin.top - margin.bottom

    const svg = d3.select(svgRef.current)
    svg.attr('width', W).attr('height', H).selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    const x = d3
      .scaleBand()
      .domain(data.map((d) => String(d.layer)))
      .range([0, innerW])
      .padding(0.15)

    const maxVal = d3.max(data, (d) => d.total) ?? 1
    const y = d3.scaleLinear().domain([0, maxVal * 1.1]).range([innerH, 0])

    // Stacked bars: attn (blue) + mlp (orange)
    const stack = d3
      .stack<(typeof data)[0]>()
      .keys(['attn', 'mlp'])
      .order(d3.stackOrderNone)

    const series = stack(data)

    const colors = ['#6366f1', '#f59e0b']

    series.forEach((s, si) => {
      g.selectAll(`rect.s${si}`)
        .data(s)
        .join('rect')
        .attr('class', `s${si}`)
        .attr('x', (d) => x(String(d.data.layer)) ?? 0)
        .attr('y', (d) => y(d[1]))
        .attr('height', (d) => Math.max(0, y(d[0]) - y(d[1])))
        .attr('width', x.bandwidth())
        .attr('fill', colors[si])
        .attr('opacity', 0.85)
        .attr('rx', 2)
    })

    // X axis — every 4th label
    const xAxis = d3.axisBottom(x).tickValues(
      data.filter((d) => d.layer % 4 === 0).map((d) => String(d.layer))
    )
    g.append('g')
      .attr('transform', `translate(0,${innerH})`)
      .call(xAxis)
      .selectAll('text')
      .attr('font-size', 9)
      .attr('fill', 'currentColor')
      .attr('opacity', 0.6)

    // Y axis
    g.append('g')
      .call(d3.axisLeft(y).ticks(4).tickFormat((d) => `${d}ms`))
      .selectAll('text')
      .attr('font-size', 9)
      .attr('fill', 'currentColor')
      .attr('opacity', 0.6)

    // Grid lines
    g.append('g')
      .attr('class', 'grid')
      .call(
        d3.axisLeft(y)
          .ticks(4)
          .tickSize(-innerW)
          .tickFormat(() => '')
      )
      .selectAll('line')
      .attr('stroke', 'currentColor')
      .attr('stroke-opacity', 0.08)
      .attr('stroke-dasharray', '3,3')

    g.select('.grid .domain').remove()
    g.select('.domain').attr('opacity', 0.2)

  }, [currentSnapshot])

  // Step-by-step timing sparkline
  const stepTimes = snapshots.slice(-40).map((s) => s.step_time_ms)
  const avgMs = stepTimes.length
    ? (stepTimes.reduce((a, b) => a + b, 0) / stepTimes.length).toFixed(1)
    : '—'

  return (
    <div className="panel">
      <div className="flex items-center justify-between mb-1">
        <h3 className="panel-title">Timing profiler</h3>
        <span className="text-xs text-text-muted font-mono">
          avg {avgMs} ms/token
        </span>
      </div>
      <p className="panel-subtitle">
        <span className="inline-block w-2 h-2 rounded-sm bg-indigo-400 mr-1" />
        Attention &nbsp;
        <span className="inline-block w-2 h-2 rounded-sm bg-amber-400 mr-1" />
        MLP — per layer, current token
      </p>
      <svg ref={svgRef} className="w-full" style={{ color: 'var(--text-muted)' }} />
      {currentSnapshot && (
        <p className="text-xs text-text-muted mt-1 font-mono">
          Step {currentSnapshot.step} total: {currentSnapshot.step_time_ms.toFixed(1)} ms
        </p>
      )}
      {!currentSnapshot && (
        <div className="empty-state">Run a prompt to profile layer timing</div>
      )}
    </div>
  )
}
