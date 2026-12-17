import sys, warnings, asyncio, nbformat
warnings.filterwarnings("ignore")
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
from nbclient import NotebookClient
path = sys.argv[1]; first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
nb = nbformat.read(path, as_version=4)
try:
    NotebookClient(nb, timeout=1800, kernel_name="barn-apc-py312").execute()
except Exception as e:
    print("EXEC ERROR:", type(e).__name__, str(e)[-2000:])
finally:
    nbformat.write(nb, path)
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code" or i < first: continue
        for o in c.get("outputs", []):
            if o.output_type == "stream": print(f"--- cell {i}\n" + o.text)
            elif o.output_type in ("execute_result", "display_data"):
                t = o.get("data", {}).get("text/plain")
                if t and "Figure" not in t: print(f"--- cell {i} (table)\n" + t)
            elif o.output_type == "error": print("ERROR", o.ename, o.evalue)
