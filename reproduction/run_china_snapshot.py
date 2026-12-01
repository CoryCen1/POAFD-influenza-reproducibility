"""Refit the original input snapshot under the same target-year protocol."""
import run_china as china


if __name__ == '__main__':
    china.DATA = china.HERE.parent / 'review_code/assets/historical_rawdata.xlsx'
    china.DATA_SHA256 = '70e90790b7d03d3baa2a29447b1e95e01af6db2e7f0e011b73e586ef9eaaf95e'
    china.DATASET_REVISION = 'archived_paper_input_unchanged'
    china.FALLBACK_CACHE = china.CACHE
    china.CACHE = china.PKG / 'data/model_features/snapshot_N35_overrides'
    china.OUT = china.HERE / 'china_snapshot_90fits'
    china.main()
