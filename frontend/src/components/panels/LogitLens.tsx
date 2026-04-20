import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { useStore } from '../../store'

export default function LogitLens() {
  const svgRef = useRef<SVGSVGElement>(null)
  const { currentSnapshot, modelInfo } = useStore()

  useEffect(() => {
    if (!svgRef.current || !currentSnapshot || !modelInfo) return

    const lens = currentSnapshot.logit_lens
    if (!lens || lens.length === 0) return

    const W = svgRef.current.parentElement?.clientWidth ?? 500
    const ROW_H = 28
    const LABEL_W = 48
    const TOKEN_W = 110
    const H = lens.length * ROW_H + 40

    const svg = d3.select(svgRef.current)
    svg.attr('width', W).attr('height', H).selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(0,20)`)

    const probScale = d3.scaleLinear()
      .domain([0, 1])
      .range([0, W - LABEL_W - TOKEN_W - 24])

    const colorScale = d3.scaleSequential(d3.interpolateViridis).domain([0, 1])

    lens.forEach(([layerIdx, tokenStr, prob], i) => {
      const y = i * ROW_H
      const row = g.append('g').attr('transform', `translate(0,${y})`)

      // Layer label
      row.append('text')
        .attr('x', LABEL_W - 6)
        .attr('y', ROW_H / 2)
        .attr('text-anchor', 'end')
        .attr('dominant-baseline', 'central')
        .attr('font-size', 10)
        .attr('fill', 'currentColor')
        .attr('opacity', 0.55)
        .text(`L${layerIdx}`)

      // Probability bar
      const barW = probScale(prob)
      row.append('rect')
        .attr('x', LABEL_W)
        .attr('y', 4)
        .attr('width', Math.max(barW, 2))
        .attr('height', ROW_H - 8)
        .attr('fill', colorScale(prob))
        .attr('rx', 3)
        .attr('opacity', 0.85)

      // Token label on bar
      row.append('text')
        .attr('x', LABEL_W + 6)
        .attr('y', ROW_H / 2)
        .attr('dominant-baseline', 'central')
        .attr('font-size', 10)
        .attr('fill', prob > 0.3 ? '#fff' : 'currentColor')
        .attr('opacity', prob > 0.3 ? 1 : 0.7)
        .text(tokenStr.length > 12 ? tokenStr.slice(0, 11) + '…' : tokenStr)

      // Prob % on right
      row.append('text')
        .attr('x', W - 4)
        .attr('y', ROW_H / 2)
        .attr('text-anchor', 'end')
        .attr('dominant-baseline', 'central')
        .attr('font-size', 10)
        .attr('fill', 'currentColor')
        .attr('opacity', 0.5)
        .text(`${(prob * 100).toFixed(1)}%`)
    })

  }, [currentSnapshot, modelInfo])

  return (
    <div className="panel">
      <h3 className="panel-title">Logit lens</h3>
      <p className="panel-subtitle">
        What each layer would predict as the next token — bar = confidence
      </p>
      <div className="overflow-y-auto" style={{ maxHeight: 360 }}>
        <svg ref={svgRef} className="w-full" style={{ color: 'var(--text-muted)' }} />
      </div>
      {!currentSnapshot && (
        <div className="empty-state">Run a prompt to see layer predictions</div>
      )}
    </div>
  )
}
