/** IndexedDB history for the browser-only deployment. Failures are reported, never fatal. */
import type { HistoryItem } from "../types";

function db(): Promise<IDBDatabase> {
  return new Promise((ok, fail) => {
    const r = indexedDB.open("leafwitness", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("history", { keyPath: "id" });
    r.onsuccess = () => ok(r.result);
    r.onerror = () => fail(r.error);
  });
}

async function tx<T>(mode: IDBTransactionMode, run: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const d = await db();
  return new Promise<T>((ok, fail) => {
    const t = d.transaction("history", mode), req = run(t.objectStore("history"));
    t.oncomplete = () => { d.close(); ok(req.result); };
    t.onerror = t.onabort = () => { d.close(); fail(t.error); };
  });
}

export const idbAdd = (h: HistoryItem) => tx("readwrite", (s) => s.put(h));
export const idbList = async () =>
  ((await tx("readonly", (s) => s.getAll())) as HistoryItem[]).sort((a, b) => b.created_at.localeCompare(a.created_at));
export const idbClear = () => tx("readwrite", (s) => s.clear());
