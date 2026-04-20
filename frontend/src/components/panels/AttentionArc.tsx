import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { useStore } from '../../store'

export default function AttentionArc() {
  const svgRef = useRef<SVGSVGElement>(null)
  const { currentSnapshot, selectedLayer, selectedHead, setSelectedHead, modelInfo } = useStore()

  useEffect(() => {
    if (!svgRef.current || !currentSnapshot) return

    const layerData = currentSnapshot.layers[selectedLayer]
    if (!layerData) return

    const attnData = layerData.attn_weights_per_head ?? null
    const meanData = layerData.attn_weights_mean ?? null
    const weights = attnData ? attnData[selectedHead] : meanData
    if (!weights || weights.length === 0) return

    // Decode token strings from input_token_ids
    const tokenIds = currentSnapshot.input_token_ids.slice(-weights.length)
    // We'll just show indices if we don't have decoded strings per-token
    const tokens = tokenIds.map((_, i) => {
      const offset = currentSnapshot.input_token_ids.length - weights.length
      return `t${offset + i}`
    })

    const W = svgRef.current.parentElement?.clientWidth ?? 500
    const H = 220
    const margin = { top: 20, right: 20, bottom: 50, left: 20 }
    const innerW = W - margin.left - margin.right

    const svg = d3.select(svgRef.current)
    svg.attr('width', W).attr('height', H).selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    const n = tokens.length
    const xScale = d3.scaleLinear().domain([0, n - 1]).range([0, innerW])

    const colorScale = d3
      .scaleSequential(d3.interpolateOranges)
      .domain([0, Math.max(...weights)])

    // Draw arcs from last token to each preceding token
    const srcIdx = n - 1
    weights.forEach((w, tgtIdx) => {
      if (tgtIdx >= n || w < 0.005) return
      const x1 = xScale(srcIdx)
      const x2 = xScale(tgtIdx)
      const midX = (x1 + x2) / 2
      const arcH = Math.abs(x1 - x2) * 0.4

      g.append('path')
        .attr('d', `M${x1},${H - margin.top - margin.bottom} Q${midX},${H - margin.top - margin.bottom - arcH} ${x2},${H - margin.top - margin.bottom}`)
        .attr('fill', 'none')
        .attr('stroke', colorScale(w))
        .attr('stroke-width', Math.max(0.5, w * 10))
        .attr('opacity', 0.75)
    })

    // Token labels at bottom
    const labelY = H - margin.top - margin.bottom + 14
    tokens.forEach((tok, i) => {
      g.append('text')
        .attr('x', xScale(i))
        .attr('y', labelY)
        .attr('text-anchor', 'middle')
        .attr('font-size', Math.min(10, innerW / n - 2))
        .attr('fill', i === srcIdx ? '#f59e0b' : 'currentColor')
        .attr('font-weight', i === srcIdx ? '600' : '400')
        .attr('opacity', 0.8)
        .text(tok.length > 6 ? tok.slice(0, 5) + '…' : tok)
    })

  }, [currentSnapshot, selectedLayer, selectedHead, modelInfo])

  const numHeads = modelInfo?.num_heads ?? 1

  return (
    <div className="panel">
      <div className="flex items-center justify-between mb-1">
        <h3 className="panel-title">Attention arcs</h3>
        <div className="flex items-center gap-2">
          <label className="panel-subtitle">Head:</label>
          <select
            className="select-sm"
            value={selectedHead}
            onChange={(e) => setSelectedHead(Number(e.target.value))}
          >
            <option value={-1}>Mean</option>
            {Array.from({ length: numHeads }, (_, i) => (
              <option key={i} value={i}>
                {i}
              </option>
            ))}
          </select>
        </div>
      </div>
      <p className="panel-subtitle">
        Arc width = attention weight from current token → each prior token
      </p>
      <svg ref={svgRef} className="w-full" style={{ color: 'var(--text-muted)' }} />
      {!currentSnapshot && (
        <div className="empty-state">Run a prompt to see attention</div>
      )}
    </div>
  )
}
