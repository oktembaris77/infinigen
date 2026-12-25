# Versioned upstream notices

These texts supplement the installed-environment audit. The corresponding
third-party projects retain their copyrights. A future release must verify the
versions and contents of its own distribution.

- [Cython 3.3.2 copying terms](https://github.com/cython/cython/blob/3.3.2/COPYING.txt) and [license](https://github.com/cython/cython/blob/3.3.2/LICENSE.txt)
- [FCL 0.7.0](https://github.com/flexible-collision-library/fcl/blob/0.7.0/LICENSE)
- [libccd 2.0](https://github.com/danfis/libccd/blob/v2.0/BSD-LICENSE)
- [OctoMap 1.9.8](https://github.com/OctoMap/octomap/blob/v1.9.8/octomap/LICENSE.txt)

The python-fcl 0.7.0.11 wheel contains libfcl 0.7.0, libccd with SONAME 2.0,
and liboctomap/liboctomath 1.9.8. The libccd SONAME locates the candidate notice.
Confirm the wheel build provenance before treating it as an exact source match.

## Blender wheel and bundled assets

The installed bpy 4.2.0 Linux wheel was verified against the official PyPI
archive and its RECORD. The build reports revision bf738fd35afe. The source
notice at that revision covers OpenEXR, OpenImageIO, MaterialX, OpenColorIO,
FreeType and OpenUSD at the versions listed beside their notices.

The installed matcap directory identifies its images as CC0 or public domain.
The studio-world HDRIs are identified as CC0 and credited to Greg Zaal.
The Workbench default uses the covered basic_1.exr matcap. Cycles ships a
separate SPDX and license inventory. Keep these notices and verify the
distribution scope of additional bundled resources individually.

- [Blender notices at the installed build revision](https://github.com/blender/blender/blob/bf738fd35afe/release/license/THIRD-PARTY-LICENSES.txt)
- [Blender wheel release](https://pypi.org/project/bpy/4.2.0/)

The installed Rtree wheel reports libspatialindex 2.1.0 through its version
API. The [matching upstream notice](https://github.com/libspatialindex/libspatialindex/blob/2.1.0/COPYING)
is included here. The OpenCV wheel already includes a Qt 5 LGPL notice.
Its DejaVu fonts carry copyright and license information in their name tables.

## Conda runtime notice reconciliation

The exact installed archives for libgcc 16.2.0, libgomp 16.2.0 and libsqlite
3.55.0 matched the SHA-256 values in the installation records. Their archive
metadata directories contain no `info/licenses` files. The other 22 of 25
Conda packages provided cached notice files. Preserve the package-level
licenses and any downstream patches for a future redistribution audit.

- [GNU libgomp license text](https://gcc.gnu.org/onlinedocs/libgomp/Copying.html)
- [GCC Runtime Library Exception](https://www.gnu.org/licenses/gcc-exception-3.1.html)
- [SQLite public-domain declaration](https://www.sqlite.org/copyright.html)

## OpenUSD default dome texture

The installed Linux bpy wheel contains the same StinsonBeach.hdr Git blob as
OpenUSD v24.05. Pixar publishes a Stinson Beach HDRI collection under
CC BY-NC-SA 4.0. The shared location and name are a provenance lead. The
published collection does not establish that this exact Hdx blob is one of
those files. The OpenUSD tag notice does not separately identify its rights.
Keep this resource out of commercial catalog use and customer redistribution
until its rights are verified. Infinigen2 does not explicitly load it.

- [OpenUSD v24.05 asset](https://github.com/PixarAnimationStudios/OpenUSD/blob/v24.05/pxr/imaging/hdx/textures/StinsonBeach.hdr)
- [Pixar Stinson Beach collection and terms](https://prod.renderman.pixar.com/piper-look-dev)

A file-open trace of standalone living-room JSON generation (seed 3) found
no opens of the installed StinsonBeach.hdr. This establishes non-use for
that command. The optional USD import path and redistribution of the
Blender wheel remain outside that evidence.

The EXR immediately preceding the OpenUSD format conversion was inspected
at revision 3e4a4ace352debe10481723df5a7ef6ede6e6ded. Its string header
fields record the editing application and format, with no specific creator
or rights field. This leaves the exact installed asset rights open.
