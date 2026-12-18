export type Answers = {
  age: number | null;
  years_since_menarche: number | null;
  reproductive_age: boolean | null;
  cycle_irregular: boolean | null;
  hyperandrogenism: boolean | null;
  professional_pcom: boolean | null;
};
export type Row = {
  id: string;
  ref: string;
  created: string;
  model: string;
  score: number;
  band: string;
  has_images?: number;
  quality_ok?: number;
};
export type Detail = {
  outlines?: { points: [number, number][]; pixels: number }[] | null;
  record: Row & {
    quality: { ok: boolean; reasons: string[]; blur_var: number };
    warnings: string[];
    limitations: string[];
    viewer: string;
    scoring: string;
    preprocessing: string;
    scoring_count: number;
    inputs: [string, number, number][];
    measures: Record<string, number | null>;
    clinical: null | {
      fields: Record<string, string | number | null>;
      notes: string[];
    };
    candidates: {
      id: number;
      cx: number;
      cy: number;
      area_px: number;
      eq_radius_px: number;
    }[];
  };
  images: Record<string, string>;
  views: Record<string, [string, string]>;
  labels: Record<string, string>;
};
export const fmt = (n: number | null) =>
  n == null ? "—" : Number(n.toFixed(4)).toString();
export const date = (s: string) => new Date(s).toLocaleString();
export const message = (e: unknown) =>
  e instanceof Error ? e.message : "Please try again.";
async function request(
  path: string,
  data?: unknown,
  method = data === undefined ? "GET" : "POST",
) {
  let response: Response;
  try {
    response = await fetch("/api/" + path, {
      method,
      headers: {
        "X-OvaNet": "local",
        "Content-Type":
          data instanceof File
            ? "application/octet-stream"
            : "application/json",
      },
      body: data instanceof File ? data : JSON.stringify(data),
    });
  } catch {
    throw Error("Cannot reach OvaNet. Check the local server and try again.");
  }
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw Error(
      error?.detail ||
        "Unable to complete this request. Check the local server.",
    );
  }
  return response;
}
export async function api<T>(
  path: string,
  data?: unknown,
  method?: string,
): Promise<T> {
  const r = await request(path, data, method);
  return r.json();
}
export async function pdf(path: string, data?: unknown) {
  const response = await request(path, data);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await response.blob());
  link.download = "OvaNet-" + Date.now() + ".pdf";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
export const discard = (id: string) =>
  request("live/" + id, undefined, "DELETE").catch(() => undefined);
