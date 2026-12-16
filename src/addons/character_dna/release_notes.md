## Major Changes

* Deprecated Blender 4.5 support

## Minor Changes

* Added **Pack DNA Files** and **Unpack DNA Files** to **File → External Data**
* Head Texture Logic now has a **Normal Format** menu between the color and normal inputs. It defaults to DirectX and also supports OpenGL.
* Added support for alternative animated mask atlas textures in Texture Logic Node
* Added **Control Rig** and a framework selector to the DNA import dialog when importing a body with Character Control Rig enabled.

## Patch Changes

* Fixed face poses moving the eye-aim target and resetting per-eye offsets and convergence. [#97](https://github.com/orgs/poly-hammer/discussions/97#discussioncomment-19812814)
* Fixed append bug causing stale DNA file data [#394](https://github.com/poly-hammer/character-dna-addon/issues/394)

## Tests Passing On

* Blender `5.2` and `5.3` (installed from blender.org)
* Unreal `5.8`, `5.9`
