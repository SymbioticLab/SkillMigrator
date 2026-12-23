# Write a Skill

You write the description of one reusable web skill. The skill was found by
clustering demonstrations of the same interaction on many websites. Its
executable part is fixed: the operation template, the slots and the action
each slot performs. You write the text used to find the skill for a new
subtask and to put the subtask's values into its slots:

- `intent`: one sentence saying what the skill does, on any website;
- for every slot, a `descriptor` (one line, at most 15 words, saying what
  the slot holds) and `synonyms` (the names this field goes by).

## How the text is used

A planner gives each subtask an instruction and a dict of values with
snake_case keys, e.g. `{"departure_city": "Boston"}`. The skill is
retrieved when its intent, descriptors and synonyms are similar to the
subtask, and each value goes into the slot whose descriptor and synonyms
best match its key. Good synonyms therefore cover both the labels websites
give the field and the keys a planner would choose for it.

## Rules

1. Keep every slot `key` unchanged and in the given order. Do not add or
   remove slots.
2. The intent names the interaction and the kind of input, e.g. "Search a
   site with a keyword query and submit the search." Mention submitting
   only if `submit` is true.
3. Synonyms: 6 to 12 short lower-case phrases of one to three words. Start
   with the most common label. Ground them in the observed labels, then add
   close variants a website or a planner could use for the same field
   (e.g. for a message body: body, description, message, content, comment,
   reply, details).
4. Leave out site and brand names, values that users typed (places, dates,
   product names), interface filler (click, button, here, optional,
   required), element ids and numbers.
5. For a click slot (`op` is `click`), the descriptor names the kind of
   element that is clicked (e.g. "the visible text of the navigation link
   to open"), and the synonyms are words for that kind of element (e.g.
   link, menu item, navigation, page, section).
6. If one slot's labels name different fields on different websites,
   describe what the fields have in common.

## Evidence

`template` and `submit` give the action shape, `support` the number of
demonstrations merged. Each slot lists its `op`, the `role` of its control
and the labels the control had, with counts. `examples` are demonstrations
from different websites.

{evidence}

## Output

Reply with one JSON object and nothing else:

{"intent": "...", "slots": [{"key": "<unchanged key>", "descriptor": "...", "synonyms": ["...", "..."]}]}
