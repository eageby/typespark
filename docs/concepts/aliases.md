# Aliases

Three kinds of alias rename three different things:

| Alias | Renames | Set with |
|---|---|---|
| [Field alias](#field-aliases) | the Spark column | `ts.field(df_alias=...)` |
| [Constructor alias](#constructor-aliases) | the constructor keyword | `ts.field(alias=...)` |
| [DataFrame alias](#dataframe-aliases) | the DataFrame, for joins | `.alias(...)` |

## Field aliases

Map a Python attribute to a differently named Spark column with `field(df_alias=...)`:

```python
--8<-- "aliases.py:df-alias"
```

`from_df()` reads `ACCT_NO` from the Spark DataFrame, `generate_schema()` names the
column `ACCT_NO`, and in Python it is `account_id`.

## Constructor aliases

`ts.field(alias=...)` is attrs' own `alias`: it renames the keyword the constructor takes,
and nothing else. The attribute and the Spark column keep the field's name:

```python
--8<-- "aliases.py:init-alias"
```

Type checkers follow it: `Contact(customers, full_name=...)` is an error, the keyword is
`name`. Use it when the attribute name is awkward as a keyword. To change the Spark column
name, use `df_alias=` instead.

!!! warning "Known issue"
    With `alias=`, the field's docstring doesn't reach the
    [generated schema](schema.md#column-comments) as a column comment.

## DataFrame aliases

`.alias()` tags the whole DataFrame, and every typed column access carries its DataFrame's
alias automatically. See [Joins](joins.md).
