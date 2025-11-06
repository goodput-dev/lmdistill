# LMDistill-rs Documentation

Welcome to the LMDistill-rs documentation! This directory contains comprehensive documentation for the project.

## 📚 Documentation Index

### Getting Started
- [**Usage Guide**](getting-started/USAGE.md) - How to use LMDistill-rs in your applications

### Development
- [**Implementation Guide**](development/IMPLEMENTATION.md) - Detailed implementation status and checklist
- [**Project Status**](development/PROJECT_STATUS.md) - Current project status with metrics and progress
- [**Test Summary**](development/TEST_SUMMARY.md) - Test coverage and results
- [**Changelog**](development/CHANGELOG.md) - Version history and release notes

### Architecture
- [**Architecture Notes**](architecture/ARCHITECTURE_NOTES.md) - High-level architecture overview
- [**Pipeline Design**](architecture/PIPELINE.md) - Data processing pipeline architecture
- [**Plugin System**](architecture/RHAI_PLUGIN_DESIGN.md) - Rhai plugin system design and implementation

### Features
- [**Fine-tuning Worker**](features/FINETUNING_WORKER.md) - Automated fine-tuning orchestration
- [**Async-NNG Upgrade**](features/UPGRADE_SUMMARY.md) - Plugin helpers, CLI tools, and async-nng upgrade details

### Research
- [**Research Overview**](research/RESEARCH_OVERVIEW.md) - Background research and related work

### Archive
- [**Old Documentation**](archive/) - Archived documentation for reference

---

## Quick Navigation

### For New Users
Start here:
1. [Usage Guide](getting-started/USAGE.md) - Learn how to use LMDistill-rs
2. [Architecture Notes](architecture/ARCHITECTURE_NOTES.md) - Understand the system design
3. [Features](features/) - Explore available features

### For Developers
Start here:
1. [Implementation Guide](development/IMPLEMENTATION.md) - Implementation checklist
2. [Project Status](development/PROJECT_STATUS.md) - Current state and roadmap
3. [Architecture Notes](architecture/ARCHITECTURE_NOTES.md) - System architecture
4. [Test Summary](development/TEST_SUMMARY.md) - Testing information

### For Contributors
Start here:
1. [Project Status](development/PROJECT_STATUS.md) - See what needs work
2. [Implementation Guide](development/IMPLEMENTATION.md) - Implementation details
3. [Plugin System](architecture/RHAI_PLUGIN_DESIGN.md) - Plugin development
4. [Changelog](development/CHANGELOG.md) - Version history

---

## Documentation Structure

```
docs/
├── README.md                          # This file - documentation index
├── getting-started/                   # User-facing guides
│   └── USAGE.md                       # How to use LMDistill-rs
├── development/                       # Development documentation
│   ├── IMPLEMENTATION.md              # Implementation status
│   ├── PROJECT_STATUS.md              # Project metrics and progress
│   ├── TEST_SUMMARY.md                # Test coverage
│   └── CHANGELOG.md                   # Version history
├── architecture/                      # System design documentation
│   ├── ARCHITECTURE_NOTES.md          # High-level architecture
│   ├── PIPELINE.md                    # Data processing pipeline
│   └── RHAI_PLUGIN_DESIGN.md          # Plugin system design
├── features/                          # Feature-specific documentation
│   ├── FINETUNING_WORKER.md           # Fine-tuning orchestration
│   └── UPGRADE_SUMMARY.md             # Recent upgrades and features
├── research/                          # Research and background
│   └── RESEARCH_OVERVIEW.md           # Related work and research
└── archive/                           # Old documentation
    ├── ARCHITECTURE.md                # Old architecture doc
    ├── LATENCY.md                     # Latency analysis
    ├── PROXY_MOTIVATION.md            # Original motivation
    └── ROUTING.md                     # Routing strategies
```

---

## Documentation by Topic

### 🚀 Getting Started
- How to install and configure
- Basic usage examples
- Common use cases

→ See [getting-started/](getting-started/)

### 🏗️ Architecture
- System design and components
- Data flow and processing
- Plugin system architecture

→ See [architecture/](architecture/)

### 🔧 Development
- Implementation status
- Testing guidelines
- Contribution workflow

→ See [development/](development/)

### ✨ Features
- Fine-tuning automation
- Plugin helpers (HTTP, LiteLLM, TensorZero, etc.)
- CLI tools
- Async-NNG message bus

→ See [features/](features/)

### 🔬 Research
- Background research
- Related work
- Academic foundations

→ See [research/](research/)

---

## Key Features Documented

### Core Functionality
- ✅ Transparent LLM proxy
- ✅ Automated clustering (HDBSCAN)
- ✅ LLM-as-Judge evaluation
- ✅ Fine-tuning orchestration
- ✅ Semantic routing
- ✅ Multi-tenant support

### Infrastructure
- ✅ NNG message bus (async)
- ✅ Sled storage backend
- ✅ Prometheus metrics
- ✅ Actix-web HTTP server

### Plugin System
- ✅ Rhai scripting engine
- ✅ HTTP client helper
- ✅ LiteLLM pricing integration
- ✅ TensorZero adapter
- ✅ Langfuse observability
- ✅ HoneyHive evaluation

### Management
- ✅ CLI tools (cluster, plugin management)
- ✅ REST API endpoints
- ✅ Configuration hot-reload

---

## Documentation Standards

All documentation in this project follows these guidelines:

### Markdown Style
- Use ATX-style headers (`#` not `===`)
- Include a table of contents for long documents
- Use code fences with language tags
- Include examples where applicable

### Structure
- Start with a brief overview
- Provide context before details
- Include usage examples
- Link to related documentation

### Maintenance
- Keep documentation in sync with code
- Update changelog with every release
- Archive outdated documentation
- Review docs quarterly

---

## Contributing to Documentation

Documentation improvements are always welcome! To contribute:

1. **Find** what needs improvement
2. **Edit** the relevant markdown file
3. **Test** that links work
4. **Submit** a pull request

### Documentation Wishlist
- [ ] API reference documentation
- [ ] Plugin development tutorial
- [ ] Deployment guide
- [ ] Performance tuning guide
- [ ] Security best practices
- [ ] Migration guide
- [ ] Troubleshooting guide

---

## Getting Help

- **Issues**: Create an issue on GitHub
- **Discussions**: Use GitHub Discussions
- **Documentation**: You're reading it!
- **Code**: Read the source (it's well-commented)

---

## Recent Updates

### Latest Features (2024-10-30)
- ✨ Plugin helper system (HTTP, LiteLLM, TensorZero, Langfuse, HoneyHive)
- ✨ CLI management tools (cluster, plugin commands)
- ⚡ Async-NNG message bus upgrade
- 📝 Comprehensive documentation organization

See [features/UPGRADE_SUMMARY.md](features/UPGRADE_SUMMARY.md) for details.

### Test Status
- **67/67 tests passing** ✅
- **100% pass rate** ✅
- **Production ready** ✅

---

## Version Information

- **Current Version**: 0.1.0
- **Rust Edition**: 2021
- **Minimum Rust Version**: 1.70+

---

*Last Updated: 2024-10-30*
