import { useLanguage } from "../language";

export class HttpError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function request(url: string, options: RequestInit = {}) {
  const timeout = AbortSignal.timeout(12000);
  const signal = options.signal ? AbortSignal.any([timeout, options.signal]) : timeout;
  const response = await fetch(url, { ...options, signal });
  if (!response.ok) {
    const detail = response.headers.get("content-type")?.startsWith("text/plain")
      ? (await response.text()).slice(0, 180) : "";
    throw new HttpError(response.status, detail || `${useLanguage.getState().tr("Request failed")} (${response.status})`);
  }
  return response;
}
