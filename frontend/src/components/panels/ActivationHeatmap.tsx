import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { useStore } from '../../store'

const CELL_H = 10
const LABEL_W = 52
const MARGIN = { top: 16, right: 16, bottom: 24, left: LABEL_W }

export default function ActivationHeatmap() {
  const svgRef = useRef<SVGSVGElement>(null)
  const { currentSnapshot, modelInfo, selectedLayer, setSelectedLayer } = useStore()

  useEffect(() => {
    if (!svgRef.current || !currentSnapshot || !modelInfo) return

    const layers = currentSnapshot.layers
    const numLayers = layers.length
    if (numLayers === 0) return

    // Build a grid: rows = layers, cols = top-K neurons (variable length)
    // Normalize values to [0,1] within each layer
    const gridData: { row: number; col: number; value: number }[] = []
    let maxCols = 0

    layers.forEach((ls, row) => {
      if (!ls.mlp_top_k_values) return
      const vals = ls.mlp_top_k_values
      maxCols = Math.max(maxCols, vals.length)
      const max = Math.max(...vals.map(Math.abs)) || 1
      vals.forEach((v, col) => {
        gridData.push({ row, col, value: Math.abs(v) / max })
      })
    })

    if (maxCols === 0) return

    const svg = d3.select(svgRef.current)
    const W = svgRef.current.parentElement?.clientWidth ?? 600
    const cellW = Math.max(2, (W - MARGIN.left - MARGIN.right) / maxCols)
    const H = numLayers * CELL_H + MARGIN.top + MARGIN.bottom

    svg.attr('width', W).attr('height', H)
    svg.selectAll('*').remove()

    const g = svg
      .append('g')
      .attr('transform', `translate(${MARGIN.left},${MARGIN.top})`)

    const colorScale = d3
      .scaleSequential(d3.interpolateInferno)
      .domain([0, 1])

    // Cells
    g.selectAll('rect.cell')
      .data(gridData)
      .join('rect')
      .attr('class', 'cell')
      .attr('x', (d) => d.col * cellW)
      .attr('y', (d) => d.row * CELL_H)
      .attr('width', cellW - 0.5)
      .attr('height', CELL_H - 0.5)
      .attr('fill', (d) => colorScale(d.value))
      .attr('rx', 1)
      .style('cursor', 'pointer')
      .on('click', (_, d) => setSelectedLayer(d.row))

    // Selected layer highlight
    g.append('rect')
      .attr('class', 'layer-highlight')
      .attr('x', 0)
      .attr('y', selectedLayer * CELL_H)
      .attr('width', maxCols * cellW)
      .attr('height', CELL_H)
      .attr('fill', 'none')
      .attr('stroke', '#60a5fa')
      .attr('stroke-width', 1.5)
      .attr('rx', 2)

    // Layer labels (every 4th)
    layers.forEach((ls, i) => {
      if (i % 4 === 0 || i === numLayers - 1) {
        g.append('text')
          .attr('x', -6)
          .attr('y', i * CELL_H + CELL_H / 2)
          .attr('text-anchor', 'end')
          .attr('dominant-baseline', 'central')
          .attr('font-size', 9)
          .attr('fill', 'currentColor')
          .attr('opacity', 0.6)
          .text(`L${i}`)
      }
    })

    // X-axis label
    g.append('text')
      .attr('x', (maxCols * cellW) / 2)
      .attr('y', numLayers * CELL_H + 14)
      .attr('text-anchor', 'middle')
      .attr('font-size', 10)
      .attr('fill', 'currentColor')
      .attr('opacity', 0.5)
      .text('Top-K neurons (sorted by activation magnitude)')

  }, [currentSnapshot, modelInfo, selectedLayer, setSelectedLayer])

  return (
    <div className="panel">
      <h3 className="panel-title">Activation heatmap</h3>
      <p className="panel-subtitle">
        Layer × neuron — brighter = stronger firing
        {currentSnapshot && (
          <span className="ml-2 token-badge">
            token: &ldquo;{currentSnapshot.token_str}&rdquo;
          </span>
        )}
      </p>
      <div className="overflow-x-hidden w-full">
        <svg ref={svgRef} className="w-full" style={{ color: 'var(--text)' }} />
      </div>
      {!currentSnapshot && (
        <div className="empty-state">Run a prompt to see activations</div>
      )}
    </div>
  )
}
