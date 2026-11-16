import os
import sys
import re
import transformers


PRUNING_COMPAT = """

def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    # Indices refer to the remaining heads after previous pruning operations.
    import torch
    heads = set(heads) - set(already_pruned_heads)
    mask = torch.ones((n_heads, head_size), dtype=torch.bool)
    for head in heads:
        offset = sum(1 for removed in already_pruned_heads if removed < head)
        mask[head - offset] = False
    indices = torch.arange(n_heads * head_size, dtype=torch.long)[mask.reshape(-1)]
    return heads, indices
"""

def fix_imports(directory):
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".py"):
                filepath = os.path.join(root, file)
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # 置換処理
                new_content = content.replace(
                    "from transformers.modeling_utils import (GenerationConfig, GenerationMixin,",
                    "from transformers import (GenerationConfig, GenerationMixin,"
                )


                # 変更があればファイルを上書き
                if new_content != content:
                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(new_content)
                    print(f"Updated: {filepath}")
                

                # transformersのversionが4.19以降でのimport修正
                # transformersのバージョンチェック
                version_parts = transformers.__version__.split('.')
                major = int(version_parts[0])
                minor = int(version_parts[1]) if len(version_parts) > 1 else 0
                if (major, minor) >= (4, 19):
                    old_import = (
                        "from transformers.modeling_utils import (PreTrainedModel,\n"
                        "                                             apply_chunking_to_forward,\n"
                        "                                             find_pruneable_heads_and_indices,\n"
                        "                                             prune_linear_layer)"
                    )
                    new_import = (
                        "from transformers.modeling_utils import PreTrainedModel\n"
                        "    from transformers.pytorch_utils import apply_chunking_to_forward, prune_linear_layer"
                    )
                    new_content2 = new_content.replace(old_import, new_import)
                    # 変更があればファイルを上書き
                    if new_content2 != content:
                        with open(filepath, "w", encoding="utf-8") as f:
                            f.write(new_content2)
                        print(f"Updated: {filepath}")


                    old_import = (
                        "from transformers.modeling_utils import (PreTrainedModel,\n"
                        "                                         apply_chunking_to_forward,\n"
                        "                                         find_pruneable_heads_and_indices,\n"
                        "                                         prune_linear_layer)"
                    )
                    new_import = (
                        "from transformers.modeling_utils import PreTrainedModel\n"
                        "from transformers.pytorch_utils import apply_chunking_to_forward, find_pruneable_heads_and_indices, prune_linear_layer"
                    )
                    new_content2 = new_content.replace(old_import, new_import)
                    # 変更があればファイルを上書き
                    if new_content2 != content:
                        with open(filepath, "w", encoding="utf-8") as f:
                            f.write(new_content2)
                        print(f"Updated: {filepath}")

                    # 置換処理
                    new_content = content.replace(
                        "from transformers.modeling_utils import apply_chunking_to_forward",
                        "from transformers.pytorch_utils import apply_chunking_to_forward"
                    )

                    # 変更があればファイルを上書き
                    if new_content != content:
                        with open(filepath, "w", encoding="utf-8") as f:
                            f.write(new_content)
                        print(f"Updated: {filepath}")

                # Transformers 5 removed this helper while MMPReTrain still calls it.
                # Keep a local implementation in the patched consumer module.
                with open(filepath, "r", encoding="utf-8") as f:
                    patched = f.read()
                if "find_pruneable_heads_and_indices(" in patched:
                    patched = re.sub(
                        r"(?m)^(\s*from transformers\.pytorch_utils import )(.*)$",
                        lambda match: match[1] + ", ".join(
                            name.strip() for name in match[2].split(",")
                            if name.strip() != "find_pruneable_heads_and_indices"),
                        patched,
                    )
                    if "\ndef find_pruneable_heads_and_indices(" not in patched:
                        patched += PRUNING_COMPAT
                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(patched)





if __name__ == "__main__":
    package_path = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "mmpretrain")
    if os.path.exists(package_path):
        fix_imports(package_path)
    else:
        print("mmpretrain package not found. Check your installation path.")