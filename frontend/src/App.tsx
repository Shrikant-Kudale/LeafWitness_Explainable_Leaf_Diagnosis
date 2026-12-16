import { useEffect, useState } from "react";
import { useApp } from "./context/app";
import Explorer from "./pages/Explorer";
import Lab from "./pages/Lab";
import Overview from "./pages/Overview";
import Sandbox from "./pages/Sandbox";
import Trace from "./pages/Trace";

const PAGES = [["overview", "Overview"], ["sandbox", "Sandbox"], ["trace", "Trace"], ["data", "Data"], ["lab", "Evaluation"]] as const;

export default function App() {
  const read = () => PAGES.find(([id]) => `#${id}` === location.hash)?.[0] ?? "overview";
  const [page, setPage] = useState<string>(read);
  const { health, notice } = useApp();
  useEffect(() => {
    const on = () => { setPage(read()); scrollTo(0, 0); };
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  const go = (p: string) => { location.hash = p; };
  const mode = health === undefined ? "Checking engine…" : health?.server_inference ? "Local Engine Connected" : "Vercel Edge Demo Mode";
  return (
    <div className="max-w-6xl mx-auto px-4 pb-16">
      <header className="flex flex-wrap items-center gap-x-8 gap-y-3 py-4 border-b-2 border-ink">
        <a href="#overview" className="text-2xl font-display font-extrabold text-leaf">LeafWitness</a>
        <nav className="flex gap-1 flex-wrap" aria-label="Pages">
          {PAGES.map(([id, name]) => <a key={id} href={`#${id}`} aria-current={page === id ? "page" : undefined}
            className={`px-3 py-1 font-bold rounded-t ${page === id ? "bg-ink text-sheet" : "hover:bg-sheet"}`}>{name}</a>)}
        </nav>
        <span className="ml-auto text-sm flex items-center gap-2 bg-sheet rounded-full px-3 py-1" title={health?.server_inference ? "The model runs in Python on this machine" : "The model runs in your browser"}>
          <span className={`w-2.5 h-2.5 rounded-full ${health === undefined ? "bg-rule" : health?.server_inference ? "bg-leaf" : "bg-tag"}`} />{mode}
        </span>
      </header>
      {notice && <p role="status" className="mt-3 bg-sulphur/30 px-3 py-2">{notice}</p>}
      <main key={page} className="page pt-8">
        {page === "overview" && <Overview go={go} />}
        {page === "sandbox" && <Sandbox />}
        {page === "trace" && <Trace go={go} />}
        {page === "data" && <Explorer />}
        {page === "lab" && <Lab />}
      </main>
    </div>
  );
}
