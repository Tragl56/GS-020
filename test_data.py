import tempfile
import unittest
from pathlib import Path

from PIL import Image
from train import inventory, split_rows


class DataTests(unittest.TestCase):
    def test_split_is_disjoint_and_preserves_all_rows(self):
        rows = [{'label': str(c), 'path': f'{c}/{i}.jpg', 'sha256': f'{c}-{i}'}
                for c in range(3) for i in range(40)]
        parts = split_rows(rows)
        self.assertEqual({k: len(v) for k, v in parts.items()},
                         {'train': 84, 'validation': 18, 'test': 18})
        self.assertEqual(len(set().union(*map(set, parts.values()))), len(rows))
        for indices in parts.values():
            self.assertEqual({rows[i]['label'] for i in indices}, {'0', '1', '2'})

    def test_duplicate_and_conflicting_content_is_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('a', 'b'):
                (root / name).mkdir()
            Image.new('RGB', (4, 4), 'red').save(root / 'a' / 'one.png')
            (root / 'a' / 'copy.png').write_bytes((root / 'a' / 'one.png').read_bytes())
            Image.new('RGB', (4, 4), 'blue').save(root / 'a' / 'conflict.png')
            (root / 'b' / 'conflict.png').write_bytes((root / 'a' / 'conflict.png').read_bytes())
            Image.new('RGB', (4, 4), 'green').save(root / 'b' / 'other.png')
            (root / 'b' / 'bad.png').write_bytes(b'not an image')
            rows, labels, audit = inventory(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual(labels, ['a', 'b'])
            self.assertEqual(audit['duplicate_copies_removed'], 1)
            self.assertEqual(len(audit['conflicting_hashes']), 1)
            self.assertEqual(len(audit['invalid']), 1)


if __name__ == '__main__':
    unittest.main()
