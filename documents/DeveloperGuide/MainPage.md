# MaterialX Overview

MaterialX is an open standard for representing rich material and look-development content in computer graphics, enabling its platform-independent description and exchange across applications and renderers.  Launched at [Industrial Light & Magic](https://www.ilm.com/) in 2012, MaterialX has been a key technology in their feature films and real-time experiences since _Star Wars: The Force Awakens_ and _Millennium Falcon: Smugglers Run_.  The project was released as open source in 2017, with companies including Sony Pictures Imageworks, Pixar, Autodesk, Adobe, and SideFX contributing to its ongoing development.  In 2021, MaterialX became the seventh hosted project of the [Academy Software Foundation](https://www.aswf.io/).

## Quick Start for Developers

- Download the latest version of the [CMake](https://cmake.org/) build system.
- Point CMake to the root of the MaterialX library and generate C++ projects for your platform and compiler.
- Select the `MATERIALX_BUILD_PYTHON` option to build Python bindings.
- Select the `MATERIALX_BUILD_VIEWER` option to build the [MaterialX Viewer](https://github.com/AcademySoftwareFoundation/MaterialX/blob/main/documents/DeveloperGuide/Viewer.md).
- Select the `MATERIALX_BUILD_GRAPH_EDITOR` option to build the [MaterialX Graph Editor](https://github.com/AcademySoftwareFoundation/MaterialX/blob/main/documents/DeveloperGuide/GraphEditor.md). 

## Supported Platforms

The MaterialX codebase requires a compiler with support for C++17, and can be built with any of the following:

- Microsoft Visual Studio 2017 or newer
- GCC 8 or newer
- Clang 5 or newer

The Python bindings for MaterialX are based on [PyBind11](https://github.com/pybind/pybind11), and support Python versions 3.9 and greater.

On macOS, you'll need to [install Xcode](https://developer.apple.com/xcode/resources/), in order to get access to the Metal Tools as well as compiler toolchains.

## Building MaterialX

### Building MaterialX C++

The MaterialX C++ libraries are automatically included when building MaterialX through CMake.

To enable OpenImageIO and OpenColorIO support in MaterialX builds, the following additional options may be used:

- `MATERIALX_BUILD_OIIO`: Requests that MaterialXRender be built with OpenImageIO in addition to stb_image, extending the set of supported image formats.  The minimum supported version of OpenImageIO is 2.2.
- `MATERIALX_BUILD_OCIO`: Requests that MaterialXGenShader be built with support for custom OpenColorIO color spaces and transforms.  The minimum supported version of OpenColorIO is 2.4.

See the [MaterialX Unit Tests](https://github.com/AcademySoftwareFoundation/MaterialX/tree/main/source/MaterialXTest) page for documentation on shader generation and render testing in GLSL, OSL, and MDL.

### Building MaterialX Python

By default, the `MATERIALX_BUILD_PYTHON` option will use the active version of Python in the developer's path.  To select a specific version of Python, use one or more of the following advanced options:

- `MATERIALX_PYTHON_VERSION`: Python version to be used in building the MaterialX Python package (e.g. `3.9`)
- `MATERIALX_PYTHON_EXECUTABLE`: Python executable to be used in building the MaterialX Python package (e.g. `C:/Python39/python.exe`)

Additional options for the generation of MaterialX Python include the following:

- `MATERIALX_PYTHON_PYBIND11_DIR`: Path to a folder containing the PyBind11 source to be used in building MaterialX Python. Defaults to the included PyBind11 source.

### Building The MaterialX Viewer

Select the `MATERIALX_BUILD_VIEWER` option to build the MaterialX Viewer.  Installation will copy the `MaterialXView` executable to a `bin/` directory within the selected install folder.

### Building API Documentation

To generate HTML documentation for the MaterialX C++ API, make sure a version of [Doxygen](https://www.doxygen.org/) is on your path, and select the advanced option `MATERIALX_BUILD_DOCS` in CMake.  This option will add a target named `MaterialXDocs` to your project, which can be built as an independent step from your development environment.

## Build Methods

MaterialX can be built through the CMake GUI, the CMake command line, or any IDE that supports CMake.  The following sections describe each of these workflows.  The MaterialX Viewer and Graph Editor depend on Git submodules, so the repository should be cloned recursively before building these components.

### CMake GUI

The CMake GUI can be used to configure MaterialX and generate project files for your platform and compiler:

1. Set **Where is the source code** to the root of the MaterialX repository.
2. Set **Where to build the binaries** to a new build folder (e.g. `MaterialX/build`).
3. Click **Configure**, and select a generator for your platform and compiler when prompted.
4. Enable any desired build options, such as `MATERIALX_BUILD_VIEWER`, and click **Configure** again to apply them.
5. Click **Generate** to create the project files.
6. Click **Open Project** to build MaterialX in your development environment, or build from the command line as described below.

### CMake Command Line

The following commands configure and build MaterialX with the default generator and compiler for your system, enabling the MaterialX Viewer and Graph Editor:

```
cd MaterialX
cmake -S . -B build -DMATERIALX_BUILD_VIEWER=ON -DMATERIALX_BUILD_GRAPH_EDITOR=ON
cmake --build build --config Release
```

The `--config` option selects the build configuration when using a multi-configuration generator such as Visual Studio or Xcode, and is ignored by single-configuration generators such as Makefiles and Ninja.

To select a specific generator and compiler, use the `-G` option and the `CMAKE_C_COMPILER` and `CMAKE_CXX_COMPILER` variables.  For example, the following commands configure MaterialX with the Ninja generator and the Clang compiler:

```
cmake -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -S . -B build
cmake --build build
```

Additional examples of command-line builds on each supported platform may be found in the [MaterialX CI workflow](https://github.com/AcademySoftwareFoundation/MaterialX/blob/main/.github/workflows/main.yml).

### IDEs

MaterialX should work in any IDE that supports CMake, or that CMake can generate a project for.  Some common IDEs are listed here to help developers get started.

#### CLion

[CLion](https://www.jetbrains.com/clion/) is a cross-platform IDE that can be used to develop MaterialX.  Additionally, it includes CMake and is free for non-commercial use.

To get started with CLion, open the MaterialX repository directly, and it will load the CMake project for you.  If you want to enable features like Python, go to `Settings -> Build, Execution and Deployment -> CMake` and configure the CMake Options, for example:

```
-DMATERIALX_BUILD_PYTHON=ON
-DMATERIALX_BUILD_VIEWER=ON
-DMATERIALX_BUILD_GRAPH_EDITOR=ON
```

To build, either select `Build -> Build Project` or select a specific configuration to build.  To install, select `Build -> Install`.

## Installing MaterialX

Building the `install` target of your project will install the MaterialX C++ and Python libraries to the folder specified by the `CMAKE_INSTALL_PREFIX` setting, and will install MaterialX Python as a third-party library in your Python environment.  Installation of MaterialX Python as a third-party library can be disabled by setting `MATERIALX_INSTALL_PYTHON` to `OFF`.

## MaterialX Versioning

Beginning with version 2.0.0, the MaterialX project follows [Semantic Versioning](https://semver.org/), where each release is identified by a *major*, *minor*, and *patch* version.  Each version number makes a specific guarantee to teams integrating MaterialX:

- A *patch* release contains only bug fixes and optimizations.  It makes no changes to any part of the MaterialX API, or to the content that a MaterialX document can contain.
- A *minor* release allows additive changes to the stable MaterialX API and to the syntax of MaterialX documents, changes to the nodes of the data libraries, and breaking changes to the evolving API, which includes shader generation and rendering.  All client code written against the stable API remains valid, and version upgrade logic maintains support for documents from all earlier versions, but documents authored in the new version can contain nodes, inputs, and syntax that earlier versions do not recognize.
- A *major* release also allows breaking changes to the stable MaterialX API and to the syntax of MaterialX documents, with version upgrade logic maintaining support for documents from all earlier versions.

The following table summarizes the changes that are allowed in each category of release:

| Component | Patch | Minor | Major |
| --- | --- | --- | --- |
| Document syntax | No changes | Additive changes only | Breaking changes allowed, with upgrade logic |
| Data libraries | Fixes to node behavior only | Changes allowed, with upgrade logic | Changes allowed, with upgrade logic |
| Stable API | No changes, with ABI compatibility | Additive changes only | Breaking changes allowed |
| Evolving API | No changes, with ABI compatibility | Breaking changes allowed | Breaking changes allowed |
| Specification | Clarifications only | Node changes and syntax additions | Syntax revisions |

Releases before version 2.0.0 used an earlier versioning system, in which the third version number represented engineering advances within a specification version, and allowed additive changes to both the data libraries and the MaterialX API.  The rules above apply only to releases with a major version of 2 or greater.

### Specification and Document Versions

Each revision of the [MaterialX Specification](https://materialx.org/Specification.html) is identified by a major and minor version, matching the major and minor versions of the MaterialX codebase that implements it.  Since a patch release makes no changes to the content that a document can contain, all patch releases of a given minor version share a single specification.

MaterialX documents are marked with the major and minor version of the specification they were authored in, for example `<materialx version="2.0">`, and they are valid to load into any MaterialX codebase with an equal or higher version.

### Documents from Earlier Versions

Upgrading of MaterialX documents from earlier versions is handled at import time by the `Document::upgradeVersion()` method, which applies the syntax and node upgrades that have occurred in each previous major and minor version, including those from releases before version 2.0.0.  This allows the syntax conventions of MaterialX and the names and interfaces of nodes to evolve over time, without invalidating documents from earlier versions or changing their visual interpretation.

### Documents from Later Versions

A MaterialX codebase is not expected to support documents from later versions, but the version of a document allows an application to distinguish future content from invalid content:

- A document with the *same* major and minor version as the codebase contains no future content.  Any node, node input, or other element that is not recognized is a data error, and should be reported as such.
- A document with a later *minor* version retains the meaning of all syntax that the codebase understands, but can contain elements and attributes that were added after the codebase was released, along with nodes, node versions, and node inputs that were added or changed.  The document is loaded without modification, and its later version is not itself a validation error.  Elements that are not recognized are reported as potential future content rather than as data errors, so that an application can advise its user that a later version of MaterialX may be required.  Because a later minor version is also allowed to change the definitions of nodes that the codebase recognizes, the later version of the document is always reported, whether or not any unrecognized elements are found.
- A document with a later *major* version is not required to retain the meaning of syntax that the codebase understands, and is reported as unsupported.

### MaterialX API Changes

The [MaterialX API](https://materialx.org/docs/api/classes.html) is divided into two tiers by module, which differ in the stability that client code should expect:

- The *stable API* consists of the MaterialXCore and MaterialXFormat modules, which are used to read, write, and edit MaterialX documents, along with their Python and JavaScript bindings.
- The *evolving API* consists of all other modules, including the shader generation and rendering modules for each target, along with their Python and JavaScript bindings.

The following rules describe the categories of API changes that are allowed in each release:

- In *patch* releases, no changes are allowed to either tier of the MaterialX API, and binary compatibility of the C++ libraries is maintained.  A shared library from a patch release can replace that of any earlier patch release of the same minor version, without recompiling client code.
- In *minor* releases, only additive changes are allowed to the stable API, while breaking changes are allowed to the evolving API.  Binary compatibility is not maintained across minor releases, so client code requires recompilation.
- In *major* releases, breaking changes are allowed to both tiers of the MaterialX API, though their benefit should be carefully weighed against their cost.

A change to the stable API is *additive* when client code written against an earlier minor version compiles without modification, and observes the same behavior from each call that it makes.  New classes, functions, methods, and overloads are additive, as are new parameters with default values that reproduce the earlier behavior of a call.  The removal or renaming of an API call is not additive, even where the call has been marked as deprecated, and neither is a change to its signature or its documented behavior, other than the fix of a bug.  An API call that is planned for removal is first marked as deprecated in a minor release, and is removed no earlier than the next major release.

The evolving API is allowed to change in minor releases so that the architecture of shader generation and rendering can continue to evolve.  Teams that integrate these modules should expect that a minor release can require updates to their code, while a patch release does not.  Breaking changes to either tier should be highlighted in the release notes for the new version.

### MaterialX Data Library Changes

MaterialX guarantees that a document from any earlier version remains valid in the current version, and maintains its visual interpretation.  This is achieved through version upgrade logic, which is associated with the major and minor version of each document, and it determines the categories of changes to the [MaterialX Data Libraries](https://github.com/AcademySoftwareFoundation/MaterialX/tree/main/libraries) that are allowed in each release:

- In *patch* releases, no changes are allowed to the interface of a node, or to the content that a document can contain.  All patch releases of a minor version share a single document version, and version upgrade logic is not applied between them.
- In *minor* and *major* releases, new nodes are allowed, along with changes to the names, versions, and interfaces of existing nodes, with the requirement that version upgrade logic be used to maintain the validity and visual interpretation of documents from earlier versions.  A new input on an existing node requires a default value that reproduces the earlier behavior of the node.
- In *minor* releases, only additive changes are allowed to the syntax rules of MaterialX documents, while in *major* releases breaking changes are allowed, under the same requirement for version upgrade logic.  A codebase is therefore able to parse any document with its own major version, including one from a later minor version.

A change to the syntax rules is *additive* when each document that is valid in an earlier minor version remains valid in the new version, with the same meaning and without the use of version upgrade logic.  New elements and attributes are additive, as a codebase preserves the elements and attributes of a document that it does not recognize.  The removal or renaming of an element or attribute is not additive, and neither is a change to its meaning.

Version upgrade logic is required only where a change affects content that was previously valid and rendered as specified.  Where a change corrects a definition that differed from the specification, such as an incorrect default value, or removes content that never functioned, such as a connection that no implementation supported or a node that was never implemented, the change is considered a fix, and is highlighted in the release notes for the new version rather than being handled by upgrade logic.

### Fixes to Nodes

The *interface* of a node is the full content of its definition, including its name and version, the names, types, and default values of its inputs and outputs, and its documentation and user interface metadata.  The *behavior* of a node is the result that it computes from its inputs, as provided by its implementations in the data libraries.

A fix to the behavior of a node is allowed in any release, including a patch release, when it improves the alignment of the node with its specification.  Such a fix can change the rendered appearance of existing documents, and this is not considered a breaking change, as the documents were not previously being rendered as specified.  Any fix that is expected to produce a visible change in rendered appearance should be discussed with the MaterialX community before it is merged, and highlighted in the release notes for the new version.

A fix to the interface of a node, such as the correction of a default value or a documentation string, is a change to its definition, and is allowed only in minor and major releases.

### Custom Node Implementations

Teams that maintain their own implementations of MaterialX nodes, in place of those provided by the data libraries, should expect the definitions of these nodes to remain unchanged across all patch releases of a minor version.  In a minor release the definitions of nodes are allowed to change, with each change highlighted in the release notes, and documents from earlier versions are upgraded at import time to reference the new definitions.

A custom implementation that is written in C++ against the shader generation modules makes use of the evolving API, and can also require updates in a minor release.

### MaterialX Content in Other Formats

The rules above maintain the validity of MaterialX documents, where version upgrade logic is applied at import time.  Where an application stores references to MaterialX nodes in another format, such as a shading network in a scene description, version upgrade logic is not applied automatically, and a minor release is allowed to change the names and interfaces of the nodes that are referenced.

Such an application should record the major and minor version of MaterialX alongside the content that it stores.  It can then maintain the validity of this content by constructing a MaterialX document of the recorded version and upgrading it with `Document::upgradeVersion()`, or by applying the node changes that are highlighted in the release notes for each later version.

### Release Branches

Major and minor releases are built from the main branch of the MaterialX repository, and the patch releases of each minor version are built from a release branch, for example `release/2.0`.  This workflow is described in the [Repository Structure and Commit Policy](https://github.com/AcademySoftwareFoundation/MaterialX/blob/main/CONTRIBUTING.md#repository-structure-and-commit-policy) section of the contributing guide.  The period over which a minor version receives patch releases is determined by the MaterialX TSC.

## Additional Links

- The main [MaterialX website](http://www.materialx.org) provides background on the project's history, industry collaborations, and recent presentations.
- The [Python Scripts](https://github.com/materialx/MaterialX/tree/main/python/Scripts) folder contains standalone examples of MaterialX Python code.
- The [MaterialX Unit Tests](https://github.com/materialx/MaterialX/tree/main/source/MaterialXTest) folder contains examples of useful patterns for MaterialX C++.
- The [MaterialX Viewer](https://github.com/materialx/MaterialX/blob/main/documents/DeveloperGuide/Viewer.md) is a complete, cross-platform C++ application based upon [MaterialX Shader Generation](https://github.com/materialx/MaterialX/blob/main/documents/DeveloperGuide/ShaderGeneration.md)
