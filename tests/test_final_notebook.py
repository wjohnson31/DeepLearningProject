import ast
import json
from pathlib import Path


def test_notebook_compiles_and_uses_the_real_part_a_interfaces():
    notebook = json.loads(Path("notebooks/Final_Colab.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    text = "\n".join(sources)
    assert 'OWNER = "person1"' in text and 'RUN_COMPLETE = True' in text
    assert '"--stage","pilot"' in text and '"--stage","complete"' in text
    assert '"--verify-dev"' in text and '"--require-experiments"' in text
    assert '"--split","test"' not in text and "run_final_evaluation.py" not in text
    scripts = set()
    for index, source in enumerate(sources):
        tree = ast.parse(source)
        compile(tree, f"notebook_cell_{index}", "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("scripts/") and node.value.endswith(".py"):
                scripts.add(node.value)
    assert scripts
    assert all(Path(name).is_file() for name in scripts)
