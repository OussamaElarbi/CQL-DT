Frozen copies of `src/action_space.py` and `src/preprocessing/feature_engineering.py`
as of commit 1240ab7, before the column-name refactor. They are used only by
`tests/test_feature_engineering.py` to check that the refactor changed column
names and nothing else. The one edit is the import in
`feature_engineering_1240ab7.py`, which points at the frozen `action_space`.
Delete this folder and the before/after tests once the refactor is accepted.
