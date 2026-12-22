function sliceNumber(file: File) {
  const matches = file.name.match(/\d+/g)
  return matches ? Number(matches[matches.length - 1]) : Number.MAX_SAFE_INTEGER
}

export function sortSliceFiles(files: File[]) {
  return [...files].sort((a, b) => sliceNumber(a) - sliceNumber(b) || a.name.localeCompare(b.name))
}
