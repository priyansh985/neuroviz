// All types mirror the Python serializer output exactly

export interface LayerData {
  layer_idx: number
  mlp_top_k_indices: number[] | null
  mlp_top_k_values: number[] | null
  attn_weights_mean: number[] | null
  attn_weights_per_head: number[][] | null
  attn_time_ms: number
  mlp_time_ms: number
  total_time_ms: number
}

export interface Snapshot {
  type: 'snapshot'
  step: number
  token_id: number
  token_str: string
  input_token_ids: number[]
  step_time_ms: number
  top_logits: [string, number][]       // [token_str, probability]
  logit_lens: [number, string, number][] // [layer_idx, token_str, probability]
  layers: LayerData[]
}

export interface ModelInfo {
  type: 'model_info'
  model_name: string
  hf_id: string
  num_layers: number
  num_heads: number
  hidden_size: number
  family: string
}

export interface StatusMessage {
  type: 'status'
  status: string
  detail: string
}

export interface DoneMessage {
  type: 'done'
  total_steps: number
  total_ms: number
}

export interface ErrorMessage {
  type: 'error'
  message: string
}

export type WSMessage = Snapshot | ModelInfo | StatusMessage | DoneMessage | ErrorMessage

export interface AvailableModel {
  id: string
  hf_id: string
  family: string
  description: string
  requires_auth: boolean
}

export interface HealthInfo {
  status: string
  device: string
  loaded_model: string | null
  is_generating: boolean
  ram_used_gb: number
  ram_total_gb: number
  gpu?: {
    name: string
    vram_total_gb: number
    vram_used_gb: number
  }
}
