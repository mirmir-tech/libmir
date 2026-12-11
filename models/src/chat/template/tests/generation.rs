use super::super::generation::untag;

#[test]
fn rewrites_generation_tags_and_keeps_whitespace_control() {
    assert_eq!(
        untag("a{%- generation %}b{% if x -%}c{% endif %}{%- endgeneration -%}d"),
        "a{%- if true %}b{% if x -%}c{% endif %}{%- endif -%}d"
    );
    assert_eq!(
        untag("{{ '{%' }} {% set generation = 1 %}"),
        "{{ '{%' }} {% set generation = 1 %}"
    );
}
