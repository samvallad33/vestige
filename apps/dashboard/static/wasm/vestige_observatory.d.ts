/* tslint:disable */
/* eslint-disable */

export class ObservatoryOffscreenRenderer {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    clear_strata_graph(): void;
    focus_on_node(idx: number): void;
    mark_node_suppressed(uid_lo: number, uid_hi: number, suppressed: boolean): void;
    node_uid_hi(idx: number): number;
    node_uid_lo(idx: number): number;
    pick_node_at_ndc(ndc_x: number, ndc_y: number): number;
    project_node_to_ndc(idx: number): Float32Array;
    reset_replay_state(): void;
    set_causal_focus_uids(flat_uid_pairs: Uint32Array): void;
    set_hovered_node(idx: number): void;
    set_node_column_and_group(idx: number, column: number, group_hash: number, suppressed: boolean): void;
    set_selected_node(idx: number): void;
    set_strata_edges(flat_quads: Uint32Array): void;
    set_top_down_plan(plan_2d: boolean): void;
    solve_strata_layout(iterations: number): void;
    upsert_strata_node(uid_lo: number, uid_hi: number, stability: number, retention: number, node_kind: number, sealed: number, is_live_birth: boolean): number;
}

export class ObservatoryRenderer {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    clear_strata_graph(): void;
    focus_on_node(idx: number): void;
    mark_node_suppressed(uid_lo: number, uid_hi: number, suppressed: boolean): void;
    node_uid_hi(idx: number): number;
    node_uid_lo(idx: number): number;
    pick_node_at_ndc(ndc_x: number, ndc_y: number): number;
    project_node_to_ndc(idx: number): Float32Array;
    reset_replay_state(): void;
    set_causal_focus_uids(flat_uid_pairs: Uint32Array): void;
    set_hovered_node(idx: number): void;
    set_node_column_and_group(idx: number, column: number, group_hash: number, suppressed: boolean): void;
    set_selected_node(idx: number): void;
    set_strata_edges(flat_quads: Uint32Array): void;
    set_top_down_plan(plan_2d: boolean): void;
    solve_strata_layout(iterations: number): void;
    upsert_strata_node(uid_lo: number, uid_hi: number, stability: number, retention: number, node_kind: number, sealed: number, is_live_birth: boolean): number;
}

export function clear_strata_graph(): void;

export function drain_audio_triggers(out_floats: Float32Array): number;

export function edge_count(): number;

export function events_dropped_count(): bigint;

export function focus_on_node(idx: number): void;

export function mark_node_suppressed(uid_lo: number, uid_hi: number, suppressed: boolean): void;

export function mount_observatory(canvas: HTMLCanvasElement): Promise<void>;

export function mount_observatory_offscreen(width: number, height: number): Promise<void>;

export function node_count(): number;

export function node_kind_at(idx: number): number;

export function node_uid_hi(idx: number): number;

export function node_uid_lo(idx: number): number;

export function orbit_camera(delta_yaw: number, delta_pitch: number): void;

export function pick_node_at_ndc(ndc_x: number, ndc_y: number): number;

export function project_node_to_ndc(idx: number): Float32Array;

export function push_telemetry_frame(bytes: Uint8Array): boolean;

export function reset_camera(): void;

export function reset_replay_state(): void;

export function set_active_sector(sector_id: number): void;

export function set_camera_orbit(yaw: number, pitch: number, distance: number): void;

export function set_causal_focus_uids(flat_uid_pairs: Uint32Array): void;

export function set_hovered_node(idx: number): void;

export function set_node_column_and_group(idx: number, column: number, group_hash: number, suppressed: boolean): void;

export function set_selected_node(idx: number): void;

export function set_strata_edges(flat_quads: Uint32Array): void;

export function set_top_down_plan(plan_2d: boolean): void;

export function solve_causal_layout(iterations: number): void;

export function solve_strata_layout(iterations: number): void;

export function step_and_render(dt_sec: number, width: number, height: number): void;

export function step_and_render_offscreen(dt_sec: number, width: number, height: number): Promise<Uint8Array>;

export function upsert_strata_node(uid_lo: number, uid_hi: number, stability: number, retention: number, node_kind: number, sealed: number, is_live_birth: boolean): number;

export function zoom_camera(delta_distance: number): void;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_observatoryoffscreenrenderer_free: (a: number, b: number) => void;
    readonly __wbg_observatoryrenderer_free: (a: number, b: number) => void;
    readonly clear_strata_graph: () => void;
    readonly drain_audio_triggers: (a: number, b: number, c: number) => number;
    readonly edge_count: () => number;
    readonly events_dropped_count: () => bigint;
    readonly focus_on_node: (a: number) => void;
    readonly mark_node_suppressed: (a: number, b: number, c: number) => void;
    readonly mount_observatory: (a: number) => number;
    readonly mount_observatory_offscreen: (a: number, b: number) => number;
    readonly node_count: () => number;
    readonly node_kind_at: (a: number) => number;
    readonly node_uid_hi: (a: number) => number;
    readonly node_uid_lo: (a: number) => number;
    readonly observatoryoffscreenrenderer_clear_strata_graph: (a: number) => void;
    readonly observatoryoffscreenrenderer_focus_on_node: (a: number, b: number) => void;
    readonly observatoryoffscreenrenderer_mark_node_suppressed: (a: number, b: number, c: number, d: number) => void;
    readonly observatoryoffscreenrenderer_node_uid_hi: (a: number, b: number) => number;
    readonly observatoryoffscreenrenderer_node_uid_lo: (a: number, b: number) => number;
    readonly observatoryoffscreenrenderer_pick_node_at_ndc: (a: number, b: number, c: number) => number;
    readonly observatoryoffscreenrenderer_project_node_to_ndc: (a: number, b: number, c: number) => void;
    readonly observatoryoffscreenrenderer_reset_replay_state: (a: number) => void;
    readonly observatoryoffscreenrenderer_set_causal_focus_uids: (a: number, b: number, c: number) => void;
    readonly observatoryoffscreenrenderer_set_hovered_node: (a: number, b: number) => void;
    readonly observatoryoffscreenrenderer_set_node_column_and_group: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly observatoryoffscreenrenderer_set_selected_node: (a: number, b: number) => void;
    readonly observatoryoffscreenrenderer_set_strata_edges: (a: number, b: number, c: number) => void;
    readonly observatoryoffscreenrenderer_set_top_down_plan: (a: number, b: number) => void;
    readonly observatoryoffscreenrenderer_solve_strata_layout: (a: number, b: number) => void;
    readonly observatoryoffscreenrenderer_upsert_strata_node: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => number;
    readonly observatoryrenderer_clear_strata_graph: (a: number) => void;
    readonly observatoryrenderer_focus_on_node: (a: number, b: number) => void;
    readonly observatoryrenderer_mark_node_suppressed: (a: number, b: number, c: number, d: number) => void;
    readonly observatoryrenderer_node_uid_hi: (a: number, b: number) => number;
    readonly observatoryrenderer_node_uid_lo: (a: number, b: number) => number;
    readonly observatoryrenderer_pick_node_at_ndc: (a: number, b: number, c: number) => number;
    readonly observatoryrenderer_project_node_to_ndc: (a: number, b: number, c: number) => void;
    readonly observatoryrenderer_reset_replay_state: (a: number) => void;
    readonly observatoryrenderer_set_causal_focus_uids: (a: number, b: number, c: number) => void;
    readonly observatoryrenderer_set_hovered_node: (a: number, b: number) => void;
    readonly observatoryrenderer_set_node_column_and_group: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly observatoryrenderer_set_selected_node: (a: number, b: number) => void;
    readonly observatoryrenderer_set_strata_edges: (a: number, b: number, c: number) => void;
    readonly observatoryrenderer_set_top_down_plan: (a: number, b: number) => void;
    readonly observatoryrenderer_solve_strata_layout: (a: number, b: number) => void;
    readonly observatoryrenderer_upsert_strata_node: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => number;
    readonly orbit_camera: (a: number, b: number) => void;
    readonly pick_node_at_ndc: (a: number, b: number) => number;
    readonly project_node_to_ndc: (a: number, b: number) => void;
    readonly push_telemetry_frame: (a: number, b: number) => number;
    readonly reset_camera: () => void;
    readonly reset_replay_state: () => void;
    readonly set_active_sector: (a: number) => void;
    readonly set_camera_orbit: (a: number, b: number, c: number) => void;
    readonly set_causal_focus_uids: (a: number, b: number) => void;
    readonly set_hovered_node: (a: number) => void;
    readonly set_node_column_and_group: (a: number, b: number, c: number, d: number) => void;
    readonly set_selected_node: (a: number) => void;
    readonly set_strata_edges: (a: number, b: number) => void;
    readonly set_top_down_plan: (a: number) => void;
    readonly solve_causal_layout: (a: number) => void;
    readonly solve_strata_layout: (a: number) => void;
    readonly step_and_render: (a: number, b: number, c: number) => void;
    readonly step_and_render_offscreen: (a: number, b: number, c: number) => number;
    readonly upsert_strata_node: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => number;
    readonly zoom_camera: (a: number) => void;
    readonly __wasm_bindgen_func_elem_1387: (a: number, b: number, c: number, d: number) => void;
    readonly __wasm_bindgen_func_elem_1402: (a: number, b: number, c: number, d: number) => void;
    readonly __wasm_bindgen_func_elem_445: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export: (a: number, b: number) => number;
    readonly __wbindgen_export2: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_export3: (a: number) => void;
    readonly __wbindgen_export4: (a: number, b: number) => void;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export5: (a: number, b: number, c: number) => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
