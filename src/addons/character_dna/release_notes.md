## Minor Changes

* Importing a DNA file whose character is already in the scene now asks whether to **Replace Existing** or **Create New**. Replace Existing updates that character and keeps its rig, animation and control rig. Create New imports a separate character with a numbered name.

## Patch Changes

* Fixed mirrored shape key names that use `Left` and `Right` with a capital letter, such as `brow_Left`, not finding their other side [#398](https://github.com/poly-hammer/character-dna-addon/pull/398)

## Tests Passing On

* Blender `5.2` and `5.3` (installed from blender.org)
* Unreal `5.8`, `5.9`
