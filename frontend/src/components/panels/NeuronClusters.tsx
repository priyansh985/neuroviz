import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { useStore } from '../../store'

/**
 * Lightweight 2D projection of layer activations.
 * We can't run full UMAP in browser without a library,
 * so we use a simple 2-principal-component projection:
 * treat each layer's top-K activation vector as a point.
 * X = sum of positive activations, Y = sum of negative activations.
 * This gives a meaningful 2D scatter showing which layers
 * are "similar" in activation character.
 */
function project(layers: { mlp_top_k_values: number[] | null; layer_idx: number }[]) {
  return layers
    .filter((l) => l.mlp_top_k_values && l.mlp_top_k_values.length > 0)
    .map((l) => {
      const vals = l.mlp_top_k_values!
      const pos = vals.filter((v) => v > 0).reduce((a, b) => a + b, 0)
      const neg = Math.abs(vals.filter((v) => v < 0).reduce((a, b) => a + b, 0))
      const norm = Math.sqrt(pos * pos + neg * neg) || 1
      return {
        layer: l.layer_idx,
        x: pos / norm,
        y: neg / norm,
        magnitude: norm,
      }
    })
}

export default function NeuronClusters() {
  const svgRef = useRef<SVGSVGElement>(null)
  const { currentSnapshot, selectedLayer, setSelectedLayer } = useStore()

  useEffect(() => {
    if (!svgRef.current || !currentSnapshot) return

    const points = project(currentSnapshot.layers)
    if (points.length === 0) return

    const W = svgRef.current.parentElement?.clientWidth ?? 400
    const H = 280
    const margin = { top: 16, right: 16, bottom: 32, left: 36 }
    const innerW = W - margin.left - margin.right
    const innerH = H - margin.top - margin.bottom

    const svg = d3.select(svgRef.current)
    svg.attr('width', W).attr('height', H).selectAll('*').remove()

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    const x = d3.scaleLinear()
      .domain(d3.extent(points, (p) => p.x) as [number, number])
      .nice()
      .range([0, innerW])

    const y = d3.scaleLinear()
      .domain(d3.extent(points, (p) => p.y) as [number, number])
      .nice()
      .range([innerH, 0])

    const sizeScale = d3.scaleSqrt()
      .domain([0, d3.max(points, (p) => p.magnitude) ?? 1])
      .range([3, 12])

    const colorScale = d3.scaleSequential(d3.interpolatePlasma)
      .domain([0, points.length - 1])

    // Grid
    g.append('g')
      .call(d3.axisLeft(y).ticks(4).tickSize(-innerW).tickFormat(() => ''))
      .selectAll('line')
      .attr('stroke', 'currentColor')
      .attr('stroke-opacity', 0.07)
    g.append('g')
      .attr('transform', `translate(0,${innerH})`)
      .call(d3.axisBottom(x).ticks(4).tickSize(-innerH).tickFormat(() => ''))
      .selectAll('line')
      .attr('stroke', 'currentColor')
      .attr('stroke-opacity', 0.07)

    g.selectAll('.domain').attr('opacity', 0.15)

    // Points
    g.selectAll('circle.neuron')
      .data(points)
      .join('circle')
      .attr('class', 'neuron')
      .attr('cx', (d) => x(d.x))
      .attr('cy', (d) => y(d.y))
      .attr('r', (d) => sizeScale(d.magnitude))
      .attr('fill', (d) => colorScale(d.layer))
      .attr('opacity', (d) => (d.layer === selectedLayer ? 1 : 0.55))
      .attr('stroke', (d) => (d.layer === selectedLayer ? '#fff' : 'none'))
      .attr('stroke-width', 1.5)
      .style('cursor', 'pointer')
      .on('click', (_, d) => setSelectedLayer(d.layer))

    // Labels for selected + every 8th
    points.forEach((p) => {
      if (p.layer === selectedLayer || p.layer % 8 === 0) {
        g.append('text')
          .attr('x', x(p.x) + 8)
          .attr('y', y(p.y))
          .attr('dominant-baseline', 'central')
          .attr('font-size', 9)
          .attr('fill', 'currentColor')
          .attr('opacity', 0.6)
          .text(`L${p.layer}`)
      }
    })

    // Axis labels
    g.append('text')
      .attr('x', innerW / 2)
      .attr('y', innerH + 26)
      .attr('text-anchor', 'middle')
      .attr('font-size', 9)
      .attr('fill', 'currentColor')
      .attr('opacity', 0.4)
      .text('Positive activation mass →')

    g.append('text')
      .attr('transform', `rotate(-90)`)
      .attr('x', -innerH / 2)
      .attr('y', -28)
      .attr('text-anchor', 'middle')
      .attr('font-size', 9)
      .attr('fill', 'currentColor')
      .attr('opacity', 0.4)
      .text('← Negative activation mass')

  }, [currentSnapshot, selectedLayer, setSelectedLayer])

  return (
    <div className="panel">
      <h3 className="panel-title">Neuron cluster space</h3>
      <p className="panel-subtitle">
        Each dot = one layer projected by activation polarity — dot size = magnitude. Click to select.
      </p>
      <svg ref={svgRef} className="w-full" style={{ color: 'var(--text-muted)' }} />
      {!currentSnapshot && (
        <div className="empty-state">Run a prompt to see cluster space</div>
      )}
    </div>
  )
}
