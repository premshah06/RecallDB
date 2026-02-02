#include "memory_store.hpp"
#include <pybind11/chrono.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(aimemory, m) {
  m.doc() = "AI Memory Store - High-performance vector database";

  py::enum_<IndexType>(m, "IndexType")
      .value("BRUTE_FORCE", IndexType::BRUTE_FORCE)
      .value("KDTREE", IndexType::KDTREE)
      .value("HNSW", IndexType::HNSW)
      .export_values();

  py::class_<MemorySearchResult>(m, "SearchResult")
      .def_readonly("id", &MemorySearchResult::id)
      .def_readonly("content", &MemorySearchResult::content)
      .def_readonly("score", &MemorySearchResult::score)
      .def_readonly("metadata", &MemorySearchResult::metadata);

  py::class_<MemoryStoreStats>(m, "MemoryStoreStats")
      .def_readonly("total_entries", &MemoryStoreStats::total_entries)
      .def_readonly("dimension", &MemoryStoreStats::dimension)
      .def_readonly("index_type", &MemoryStoreStats::index_type)
      .def_readonly("avg_search_time_ms", &MemoryStoreStats::avg_search_time_ms)
      .def_readonly("memory_usage_bytes",
                    &MemoryStoreStats::memory_usage_bytes);

  py::class_<MemoryStore>(m, "MemoryStore")
      .def(py::init<size_t, IndexType>(), py::arg("dimension"),
           py::arg("index_type") = IndexType::HNSW)
      .def("add", &MemoryStore::add, py::arg("embedding"), py::arg("content"),
           py::arg("metadata") = std::unordered_map<std::string, std::string>{})
      .def("search", &MemoryStore::search, py::arg("query_embedding"),
           py::arg("k") = 10, py::arg("threshold") = 0.0f,
           py::arg("filter") = std::unordered_map<std::string, std::string>{})
      .def("remove", &MemoryStore::remove)
      .def("get",
           [](MemoryStore &self, const std::string &id) -> py::object {
             auto entry = self.get(id);
             if (!entry)
               return py::none();
             return py::cast(entry.value());
           })
      .def("save", &MemoryStore::save)
      .def("load", &MemoryStore::load)
      .def("size", &MemoryStore::size)
      .def("clear", &MemoryStore::clear)
      .def("rebuild_index", &MemoryStore::rebuild_index)
      .def("get_stats", &MemoryStore::get_stats)
      .def("__len__", &MemoryStore::size);

  py::class_<MemoryEntry>(m, "MemoryEntry")
      .def_readonly("content", &MemoryEntry::content)
      .def_readonly("metadata", &MemoryEntry::metadata)
      .def_readonly("created_at", &MemoryEntry::created_at)
      .def_readonly("accessed_at", &MemoryEntry::accessed_at)
      .def_readonly("access_count", &MemoryEntry::access_count);
}
