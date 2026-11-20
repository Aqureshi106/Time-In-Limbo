"""Exercise Axel's updated schema and our handoff together, using synthetic data."""
import duckdb
import pandas as pd
import pytest

from data.pipeline import build_wide_query, extract_and_verify
from data.prepare_features import FEATURE_CANDIDATES, prepare


def test_axel_extract_to_elhadji_preparation(tmp_path):
    with duckdb.connect() as con:
        con.sql("""
            ATTACH ':memory:' AS eoir;
            CREATE TABLE eoir.cases (IDNCASE INTEGER, NAT VARCHAR, LANG VARCHAR);
            INSERT INTO eoir.cases VALUES (100, 'NA', 'EN'), (101, 'MX', 'SP'), (102, NULL, NULL);
            CREATE TABLE eoir.proceedings (
                IDNPROCEEDING INTEGER, IDNCASE INTEGER, BASE_CITY_CODE VARCHAR,
                CUSTODY VARCHAR, OSC_DATE DATE, COMP_DATE DATE, CASE_TYPE VARCHAR,
                DEC_CODE VARCHAR, DEC_TYPE VARCHAR, OTHER_COMP VARCHAR, ABSENTIA VARCHAR);
            INSERT INTO eoir.proceedings VALUES
                (1,100,'NYC','D','2024-01-01','2024-02-01','RMV','X','0',NULL,'N'),
                (2,101,'NYB','N','2024-01-01','2024-02-01','RMV',NULL,'W','C','N'),
                (3,102,'NYV',NULL,'2024-01-01',NULL,'RMV',NULL,NULL,NULL,NULL),
                (4,100,'NEW','D','2024-03-01','2024-01-01','RMV','R','O',NULL,'N'),
                (5,100,'NYC','D','2024-01-01',NULL,'OTHER',NULL,NULL,NULL,NULL),
                (6,100,'LAX','D','2024-01-01',NULL,'RMV',NULL,NULL,NULL,NULL),
                (7,100,'NYC','D','2021-01-01',NULL,'RMV',NULL,NULL,NULL,NULL);
            CREATE TABLE eoir.lu_base_city (BASE_CITY_CODE VARCHAR);
            INSERT INTO eoir.lu_base_city VALUES ('NYC'),('NYC'),('NYB'),('NYV'),('NEW'),('LAX');
            CREATE TABLE eoir.lu_custody_status (strCode VARCHAR, strDescription VARCHAR);
            INSERT INTO eoir.lu_custody_status VALUES ('D','Detained'),('D','Detained'),('N','Never Detained');
            CREATE TABLE eoir.representatives (IDNCASE INTEGER, E_28_DATE DATE);
            INSERT INTO eoir.representatives VALUES
                (100,'2024-01-10'), (100,'2024-01-20'), (101,'2023-12-01'), (102,NULL);
        """)
        for dated in (False, True):
            path = tmp_path / f"extract-{dated}.csv"
            extract_and_verify(con, build_wide_query(dated), str(path))
            raw = pd.read_csv(path, dtype="string", keep_default_na=False)
            assert set(raw.proceeding_id) == {"1", "2", "3", "4"}
            assert raw.proceeding_id.is_unique
            assert raw.set_index("proceeding_id").loc["1", "nationality"] == "NA"
            accepted, rejected, audit = prepare(raw, as_of="2024-04-01", provisional=True)
            accepted = accepted.set_index("proceeding_id", drop=False)
            assert accepted.loc["1", "event"] == 1
            assert accepted.loc["2", "event"] == 0
            assert accepted.loc["2", "duration_days"] == 31
            assert accepted.loc["3", "duration_days"] == 91
            assert accepted.loc["3", "custody_status"] == "Unknown"
            assert rejected.iloc[0].proceeding_id == "4"
            assert "completion_before_filing" in rejected.iloc[0].exclusion_reasons
            assert pd.isna(accepted.loc["1", "dec_type"])
            assert accepted.loc["1", "raw_dec_type"] == "0"
            assert audit["invalid_dec_type_source"] == 1
            assert not {"nationality", "language", "completion_date", "dec_type", "event", "duration_days"} & set(FEATURE_CANDIDATES)
            if dated:
                assert not accepted.loc["1", "attorney_recorded_by_filing"]
                assert accepted.loc["2", "attorney_recorded_by_filing"]
                assert pd.isna(accepted.loc["3", "attorney_recorded_by_filing"])
            else:
                assert accepted.attorney_recorded_by_filing.isna().all()
            with pytest.raises(FileExistsError):
                extract_and_verify(con, build_wide_query(dated), str(path))


@pytest.mark.parametrize("query", [
    "SELECT * FROM (VALUES (1),(1)) t(proceeding_id)",
    "SELECT NULL AS proceeding_id",
])
def test_invalid_primary_keys_prevent_export(tmp_path, query):
    path = tmp_path / "invalid.csv"
    with duckdb.connect() as con, pytest.raises(ValueError):
        extract_and_verify(con, query, str(path))
    assert not path.exists()
