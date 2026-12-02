# GeographicLib geoid data

`egm96-5.tar.bz2` is the EGM96 5-minute geoid dataset used by MAVROS. It is
the upstream GeographicLib archive from
<https://downloads.sourceforge.net/project/geographiclib/geoids-distrib/egm96-5.tar.bz2>.
SHA-256: `c46224f8f723dc915d97179f4e1580a98d6c742fe2b82cd8fef0ecaaad13e614`.

The archive is unpacked into `/usr/share/GeographicLib` in the ROS Noetic
image. Keeping this pinned input in the build context avoids a slow,
non-deterministic SourceForge mirror lookup during each Docker build.
