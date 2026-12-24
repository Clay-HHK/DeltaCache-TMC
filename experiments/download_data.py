"""Download the evaluated graphs into the layout expected by the config files."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--datasets', nargs='+', choices=('planetoid', 'coauthor', 'ogbn_arxiv'),
                        default=['planetoid', 'coauthor', 'ogbn_arxiv'])
    args = parser.parse_args()
    from torch_geometric.datasets import Coauthor, Planetoid
    if 'planetoid' in args.datasets:
        for name in ('Cora', 'PubMed'):
            Planetoid(root=str(args.data_root / 'Planetoid'), name=name)
    if 'coauthor' in args.datasets:
        for folder, name in (('coauthor_cs', 'CS'), ('coauthor_physics', 'Physics')):
            Coauthor(root=str(args.data_root / 'coauthor' / folder), name=name)
    if 'ogbn_arxiv' in args.datasets:
        from ogb.nodeproppred import PygNodePropPredDataset
        PygNodePropPredDataset(name='ogbn-arxiv', root=str(args.data_root / 'ogbn_arxiv'))


if __name__ == '__main__':
    main()
