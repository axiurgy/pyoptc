//! Cranelift SSA IR lowering and native JIT compilation for pyoptc.

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, AbiParam, Block, InstBuilder, MemFlagsData, Signature, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module};
use rustpython_parser::ast::{
    self, BoolOp, CmpOp, Constant, Expr, Operator, Ranged, Stmt, StmtFunctionDef, UnaryOp,
};

use crate::frontend::ParsedModule;
use crate::types::{offset_to_line_col, DiagLevel, Diagnostic, FnSig, PyType};

/// Owns the compiled JIT machine code and exposes function pointers by name.
///
/// # Safety / Lifetime Invariant
/// Function pointers returned by `get_fn_ptr` point into JIT memory owned by `_module`
/// and are only valid while this `CompiledEngine` remains alive. Callers must ensure
/// no thread is executing a returned function pointer when `CompiledEngine` is dropped.
pub struct CompiledEngine {
    _module: JITModule,
    fn_ptrs: HashMap<String, *const u8>,
    sigs: HashMap<String, FnSig>,
}

// SAFETY: After `finalize_definitions()`, JIT code pages and lookup maps are immutable
// until `Drop`; ownership can safely move across threads while no call is in flight.
unsafe impl Send for CompiledEngine {}

impl CompiledEngine {
    /// Returns the raw native entry pointer for `name`, valid only while `&self` is alive.
    pub fn get_fn_ptr(&self, name: &str) -> Option<*const u8> {
        self.fn_ptrs.get(name).copied()
    }

    pub fn get_sig(&self, name: &str) -> Option<&FnSig> {
        self.sigs.get(name)
    }
}

#[derive(Clone, Copy)]
enum VarStorage {
    Scalar { var: Variable, ty: PyType },
    Buffer { ptr: Variable, len: Variable, ty: PyType },
}

#[derive(Clone, Copy)]
struct LoopTargets {
    continue_block: Block,
    break_block: Block,
}

struct RuntimeFuncs {
    pow_i64: FuncId,
    set_error: FuncId,
    has_error: FuncId,
    enter_call: FuncId,
    leave_call: FuncId,
}

/// Maximum number of 8-byte elements addressable without shifting past signed i64::MAX.
const MAX_BUF_ELEMS: i64 = i64::MAX >> 3;
/// Maximum AST lowering recursion depth to prevent stack overflow on pathological inputs.
const MAX_AST_DEPTH: usize = 256;

pub fn compile_module(
    parsed: ParsedModule,
    source: &str,
) -> Result<CompiledEngine, Vec<Diagnostic>> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("use_colocated_libcalls", "false")
        .map_err(|e| vec![internal_err(format!("cranelift flag error: {}", e))])?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| vec![internal_err(format!("cranelift flag error: {}", e))])?;
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| vec![internal_err(format!("cranelift opt_level error: {}", e))])?;

    let isa_builder = cranelift_native::builder()
        .map_err(|e| vec![internal_err(format!("host ISA unsupported: {}", e))])?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| vec![internal_err(format!("ISA creation failed: {}", e))])?;

    let mut jit_builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    jit_builder.symbol("pyopt_pow_i64", pyoptc_rt::pyopt_pow_i64 as *const u8);
    jit_builder.symbol("pyopt_rt_set_error", pyoptc_rt::pyopt_rt_set_error as *const u8);
    jit_builder.symbol("pyopt_rt_has_error", pyoptc_rt::pyopt_rt_has_error as *const u8);
    jit_builder.symbol("pyopt_rt_enter_call", pyoptc_rt::pyopt_rt_enter_call as *const u8);
    jit_builder.symbol("pyopt_rt_leave_call", pyoptc_rt::pyopt_rt_leave_call as *const u8);

    let mut module = JITModule::new(jit_builder);
    let target_config = module.target_config();
    let ptr_type = target_config.pointer_type();

    // Declare runtime helpers
    let rt_funcs = declare_runtime_funcs(&mut module)?;

    // Pass 1: Declare all user functions with mangled symbol names (`pyopt_user_<name>`)
    // so user functions can never collide with runtime helpers (`pyopt_*`) or libc symbols.
    let mut declared: HashMap<String, (FuncId, FnSig)> = HashMap::new();
    for (sig, _) in &parsed.functions {
        let cl_sig = build_cl_signature(&module, sig, ptr_type);
        let mangled = format!("pyopt_user_{}", sig.name);
        let id = module
            .declare_function(&mangled, Linkage::Export, &cl_sig)
            .map_err(|e| vec![internal_err(format!("declare `{}` failed: {}", sig.name, e))])?;
        declared.insert(sig.name.clone(), (id, sig.clone()));
    }

    // Pass 2: Lower each function body to Cranelift SSA IR and compile.
    let mut ctx = module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();

    for (sig, func_ast) in &parsed.functions {
        let (func_id, _) = declared.get(&sig.name).unwrap();
        ctx.func.signature = build_cl_signature(&module, sig, ptr_type);

        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let mut compiler = FnCompiler {
                builder: &mut builder,
                module: &mut module,
                ptr_type,
                source,
                sig,
                declared: &declared,
                rt: &rt_funcs,
                vars: HashMap::new(),
                loops: Vec::new(),
                terminated: false,
                depth: 0,
            };
            compiler.compile_function(func_ast)?;
            builder.finalize(target_config);
        }

        module
            .define_function(*func_id, &mut ctx)
            .map_err(|e| vec![internal_err(format!("codegen `{}` failed: {}", sig.name, e))])?;
        module.clear_context(&mut ctx);
    }

    module
        .finalize_definitions()
        .map_err(|e| vec![internal_err(format!("JIT finalize failed: {}", e))])?;

    let mut fn_ptrs = HashMap::new();
    let mut sigs = HashMap::new();
    for (name, (id, sig)) in declared {
        let ptr = module.get_finalized_function(id);
        fn_ptrs.insert(name.clone(), ptr);
        sigs.insert(name, sig);
    }

    Ok(CompiledEngine {
        _module: module,
        fn_ptrs,
        sigs,
    })
}

fn declare_runtime_funcs(module: &mut JITModule) -> Result<RuntimeFuncs, Vec<Diagnostic>> {
    let mut bin_i64_sig = module.make_signature();
    bin_i64_sig.params.push(AbiParam::new(types::I64));
    bin_i64_sig.params.push(AbiParam::new(types::I64));
    bin_i64_sig.returns.push(AbiParam::new(types::I64));

    let pow_i64 = module
        .declare_function("pyopt_pow_i64", Linkage::Import, &bin_i64_sig)
        .map_err(|e| vec![internal_err(format!("declare rt pow: {}", e))])?;

    let mut set_err_sig = module.make_signature();
    set_err_sig.params.push(AbiParam::new(types::I32));
    let set_error = module
        .declare_function("pyopt_rt_set_error", Linkage::Import, &set_err_sig)
        .map_err(|e| vec![internal_err(format!("declare rt set_error: {}", e))])?;

    let mut has_err_sig = module.make_signature();
    has_err_sig.returns.push(AbiParam::new(types::I8));
    let has_error = module
        .declare_function("pyopt_rt_has_error", Linkage::Import, &has_err_sig)
        .map_err(|e| vec![internal_err(format!("declare rt has_error: {}", e))])?;

    let mut enter_sig = module.make_signature();
    enter_sig.returns.push(AbiParam::new(types::I8));
    let enter_call = module
        .declare_function("pyopt_rt_enter_call", Linkage::Import, &enter_sig)
        .map_err(|e| vec![internal_err(format!("declare rt enter_call: {}", e))])?;

    let leave_sig = module.make_signature();
    let leave_call = module
        .declare_function("pyopt_rt_leave_call", Linkage::Import, &leave_sig)
        .map_err(|e| vec![internal_err(format!("declare rt leave_call: {}", e))])?;

    Ok(RuntimeFuncs {
        pow_i64,
        set_error,
        has_error,
        enter_call,
        leave_call,
    })
}

fn build_cl_signature(module: &JITModule, sig: &FnSig, ptr_type: types::Type) -> Signature {
    let mut cl_sig = module.make_signature();
    for p in &sig.params {
        match p.ty {
            PyType::Int => cl_sig.params.push(AbiParam::new(types::I64)),
            PyType::Float => cl_sig.params.push(AbiParam::new(types::F64)),
            PyType::Bool => cl_sig.params.push(AbiParam::new(types::I8)),
            PyType::BufInt | PyType::BufFloat => {
                // Zero-copy buffer ABI: (data_ptr, length)
                cl_sig.params.push(AbiParam::new(ptr_type));
                cl_sig.params.push(AbiParam::new(types::I64));
            }
            PyType::Void => {}
        }
    }
    match sig.ret {
        PyType::Int => cl_sig.returns.push(AbiParam::new(types::I64)),
        PyType::Float => cl_sig.returns.push(AbiParam::new(types::F64)),
        PyType::Bool => cl_sig.returns.push(AbiParam::new(types::I8)),
        PyType::Void | PyType::BufInt | PyType::BufFloat => {}
    }
    cl_sig
}

fn cl_scalar_type(ty: PyType) -> types::Type {
    match ty {
        PyType::Int => types::I64,
        PyType::Float => types::F64,
        PyType::Bool => types::I8,
        _ => types::I64,
    }
}

struct FnCompiler<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    module: &'a mut JITModule,
    ptr_type: types::Type,
    source: &'a str,
    sig: &'a FnSig,
    declared: &'a HashMap<String, (FuncId, FnSig)>,
    rt: &'a RuntimeFuncs,
    vars: HashMap<String, VarStorage>,
    loops: Vec<LoopTargets>,
    terminated: bool,
    depth: usize,
}

impl<'a, 'b> FnCompiler<'a, 'b> {
    fn err(&self, byte_offset: usize, code: &'static str, msg: impl Into<String>) -> Vec<Diagnostic> {
        let (line, col) = offset_to_line_col(self.source, byte_offset);
        vec![Diagnostic {
            level: DiagLevel::Error,
            code,
            line,
            col,
            message: msg.into(),
        }]
    }

    /// Emit an early sentinel return matching `self.sig.ret` without modifying `RT_ERROR`.
    fn emit_sentinel_return(&mut self) {
        match self.sig.ret {
            PyType::Void => {
                self.builder.ins().return_(&[]);
            }
            PyType::Int => {
                let z = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().return_(&[z]);
            }
            PyType::Float => {
                let z = self.builder.ins().f64const(0.0);
                self.builder.ins().return_(&[z]);
            }
            PyType::Bool => {
                let z = self.builder.ins().iconst(types::I8, 0);
                self.builder.ins().return_(&[z]);
            }
            _ => {
                self.builder.ins().return_(&[]);
            }
        }
    }

    /// Record a thread-local runtime trap code and return a zero/void sentinel from the current function.
    fn emit_trap_and_return(&mut self, err_code: i32) {
        let fref = self
            .module
            .declare_func_in_func(self.rt.set_error, self.builder.func);
        let code_v = self.builder.ins().iconst(types::I32, err_code as i64);
        self.builder.ins().call(fref, &[code_v]);
        self.emit_sentinel_return();
    }

    fn compile_function(&mut self, func: &StmtFunctionDef) -> Result<(), Vec<Diagnostic>> {
        let entry = self.builder.create_block();
        self.builder.append_block_params_for_function_params(entry);
        self.builder.switch_to_block(entry);
        self.builder.seal_block(entry);

        // Bind function parameters into Cranelift SSA variables
        let block_params: Vec<Value> = self.builder.block_params(entry).to_vec();
        let mut param_idx = 0;
        for p in &self.sig.params {
            match p.ty {
                PyType::Int | PyType::Float | PyType::Bool => {
                    let v = self.builder.declare_var(cl_scalar_type(p.ty));
                    self.builder.def_var(v, block_params[param_idx]);
                    param_idx += 1;
                    self.vars.insert(p.name.clone(), VarStorage::Scalar { var: v, ty: p.ty });
                }
                PyType::BufInt | PyType::BufFloat => {
                    let ptr_v = self.builder.declare_var(self.ptr_type);
                    let len_v = self.builder.declare_var(types::I64);
                    self.builder.def_var(ptr_v, block_params[param_idx]);
                    self.builder.def_var(len_v, block_params[param_idx + 1]);
                    param_idx += 2;
                    self.vars.insert(
                        p.name.clone(),
                        VarStorage::Buffer {
                            ptr: ptr_v,
                            len: len_v,
                            ty: p.ty,
                        },
                    );
                }
                PyType::Void => {}
            }
        }

        for stmt in &func.body {
            if self.terminated {
                break;
            }
            self.compile_stmt(stmt)?;
        }

        // Implicit return if control reaches the end of the function
        if !self.terminated {
            match self.sig.ret {
                PyType::Void => {
                    self.builder.ins().return_(&[]);
                }
                PyType::Int => {
                    let z = self.builder.ins().iconst(types::I64, 0);
                    self.builder.ins().return_(&[z]);
                }
                PyType::Float => {
                    let z = self.builder.ins().f64const(0.0);
                    self.builder.ins().return_(&[z]);
                }
                PyType::Bool => {
                    let z = self.builder.ins().iconst(types::I8, 0);
                    self.builder.ins().return_(&[z]);
                }
                _ => {
                    self.builder.ins().return_(&[]);
                }
            }
        }
        Ok(())
    }

    fn declare_or_assign(&mut self, name: &str, val: Value, ty: PyType, offset: usize) -> Result<(), Vec<Diagnostic>> {
        if let Some(existing) = self.vars.get(name).copied() {
            match existing {
                VarStorage::Scalar { var, ty: existing_ty } => {
                    let coerced = self.coerce_scalar(val, ty, existing_ty, offset)?;
                    self.builder.def_var(var, coerced);
                    Ok(())
                }
                VarStorage::Buffer { .. } => Err(self.err(
                    offset,
                    "PYOPT-TYPE03",
                    format!("cannot reassign buffer variable `{}` to a scalar", name),
                )),
            }
        } else {
            let var = self.builder.declare_var(cl_scalar_type(ty));
            self.builder.def_var(var, val);
            self.vars.insert(name.to_string(), VarStorage::Scalar { var, ty });
            Ok(())
        }
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<(), Vec<Diagnostic>> {
        if self.depth >= MAX_AST_DEPTH {
            return Err(self.err(
                stmt.range().start().to_usize(),
                "PYOPT-DEPTH01",
                "AST nesting depth exceeds maximum supported limit (256)",
            ));
        }
        self.depth += 1;
        let result = self.compile_stmt_inner(stmt);
        self.depth -= 1;
        result
    }

    fn compile_stmt_inner(&mut self, stmt: &Stmt) -> Result<(), Vec<Diagnostic>> {
        match stmt {
            Stmt::Pass(_) => Ok(()),
            Stmt::Expr(e) => {
                // Skip docstrings cleanly
                if matches!(e.value.as_ref(), Expr::Constant(c) if matches!(c.value, Constant::Str(_))) {
                    return Ok(());
                }
                let _ = self.compile_expr(&e.value)?;
                Ok(())
            }
            Stmt::Return(ret) => {
                match (&ret.value, self.sig.ret) {
                    (None, PyType::Void) => {
                        self.builder.ins().return_(&[]);
                    }
                    (Some(_), PyType::Void) => {
                        return Err(self.err(
                            ret.range.start().to_usize(),
                            "PYOPT-RET01",
                            "returning a value from a `-> None` function",
                        ));
                    }
                    (Some(expr), ret_ty) => {
                        let (v, ty) = self.compile_expr(expr)?;
                        let coerced = self.coerce_scalar(v, ty, ret_ty, ret.range.start().to_usize())?;
                        self.builder.ins().return_(&[coerced]);
                    }
                    (None, _) => {
                        return Err(self.err(
                            ret.range.start().to_usize(),
                            "PYOPT-RET02",
                            "bare `return` in a function with a non-None return type",
                        ));
                    }
                }
                self.terminated = true;
                Ok(())
            }
            Stmt::Assign(assign) => {
                if assign.targets.len() != 1 {
                    return Err(self.err(
                        assign.range.start().to_usize(),
                        "PYOPT-SYN01",
                        "chained assignments (`a = b = ...`) are not supported yet in v1",
                    ));
                }
                let (val, ty) = self.compile_expr(&assign.value)?;
                match &assign.targets[0] {
                    Expr::Name(n) => {
                        self.declare_or_assign(n.id.as_str(), val, ty, n.range.start().to_usize())
                    }
                    Expr::Subscript(sub) => self.compile_buffer_store(sub, val, ty),
                    other => Err(self.err(
                        other.range().start().to_usize(),
                        "PYOPT-SYN02",
                        "unsupported assignment target in v1",
                    )),
                }
            }
            Stmt::AnnAssign(ann) => {
                if let Some(value) = &ann.value {
                    let target_ty = crate::frontend::parse_type_annotation(&ann.annotation, self.source)
                        .map_err(|d| vec![d])?;
                    let (val, expr_ty) = self.compile_expr(value)?;
                    let coerced = self.coerce_scalar(val, expr_ty, target_ty, ann.range.start().to_usize())?;
                    if let Expr::Name(n) = ann.target.as_ref() {
                        self.declare_or_assign(n.id.as_str(), coerced, target_ty, n.range.start().to_usize())
                    } else {
                        Err(self.err(
                            ann.range.start().to_usize(),
                            "PYOPT-SYN03",
                            "annotated assignment target must be a variable name",
                        ))
                    }
                } else {
                    Ok(())
                }
            }
            Stmt::AugAssign(aug) => {
                let offset = aug.range.start().to_usize();
                match aug.target.as_ref() {
                    Expr::Name(n) => {
                        let (lhs_v, lhs_ty) = self.load_scalar_var(n.id.as_str(), offset)?;
                        let (rhs_v, rhs_ty) = self.compile_expr(&aug.value)?;
                        let (res_v, res_ty) =
                            self.compile_binop_vals(&aug.op, lhs_v, lhs_ty, rhs_v, rhs_ty, offset)?;
                        self.declare_or_assign(n.id.as_str(), res_v, res_ty, offset)
                    }
                    Expr::Subscript(sub) => {
                        self.compile_buffer_augassign(sub, &aug.op, &aug.value, offset)
                    }
                    _ => Err(self.err(offset, "PYOPT-SYN04", "unsupported augmented assignment target")),
                }
            }
            Stmt::If(if_stmt) => self.compile_if(if_stmt),
            Stmt::While(while_stmt) => self.compile_while(while_stmt),
            Stmt::For(for_stmt) => self.compile_for(for_stmt),
            Stmt::Break(b) => {
                let target = self
                    .loops
                    .last()
                    .ok_or_else(|| self.err(b.range.start().to_usize(), "PYOPT-CTL01", "`break` outside loop"))?
                    .break_block;
                self.builder.ins().jump(target, &[]);
                self.terminated = true;
                Ok(())
            }
            Stmt::Continue(c) => {
                let target = self
                    .loops
                    .last()
                    .ok_or_else(|| self.err(c.range.start().to_usize(), "PYOPT-CTL02", "`continue` outside loop"))?
                    .continue_block;
                self.builder.ins().jump(target, &[]);
                self.terminated = true;
                Ok(())
            }
            other => Err(self.err(
                other.range().start().to_usize(),
                "PYOPT-UNSUP01",
                "statement kind not yet supported in v1 static subset",
            )),
        }
    }

    fn compile_if(&mut self, if_stmt: &ast::StmtIf) -> Result<(), Vec<Diagnostic>> {
        let (cond_v, cond_ty) = self.compile_expr(&if_stmt.test)?;
        let cond_bool = self.emit_to_bool(cond_v, cond_ty);

        let then_block = self.builder.create_block();
        let else_block = self.builder.create_block();
        let merge_block = self.builder.create_block();

        self.builder.ins().brif(cond_bool, then_block, &[], else_block, &[]);

        let pre_vars = self.vars.clone();

        // Then branch
        self.builder.switch_to_block(then_block);
        self.builder.seal_block(then_block);
        self.terminated = false;
        for s in &if_stmt.body {
            if self.terminated {
                break;
            }
            self.compile_stmt(s)?;
        }
        let then_terminated = self.terminated;
        let then_vars = self.vars.clone();
        if !then_terminated {
            self.builder.ins().jump(merge_block, &[]);
        }

        // Else branch
        self.vars = pre_vars.clone();
        self.builder.switch_to_block(else_block);
        self.builder.seal_block(else_block);
        self.terminated = false;
        for s in &if_stmt.orelse {
            if self.terminated {
                break;
            }
            self.compile_stmt(s)?;
        }
        let else_terminated = self.terminated;
        let else_vars = self.vars.clone();
        if !else_terminated {
            self.builder.ins().jump(merge_block, &[]);
        }

        self.builder.switch_to_block(merge_block);
        self.builder.seal_block(merge_block);
        self.vars = match (then_terminated, else_terminated) {
            (true, false) => else_vars,
            (false, true) => then_vars,
            _ => pre_vars,
        };
        self.terminated = then_terminated && else_terminated;
        Ok(())
    }

    fn compile_while(&mut self, w: &ast::StmtWhile) -> Result<(), Vec<Diagnostic>> {
        if !w.orelse.is_empty() {
            return Err(self.err(
                w.range.start().to_usize(),
                "PYOPT-CTL03",
                "`while ... else:` clauses are not supported in v1",
            ));
        }
        let header = self.builder.create_block();
        let body = self.builder.create_block();
        let exit = self.builder.create_block();

        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(header);

        let (cond_v, cond_ty) = self.compile_expr(&w.test)?;
        let cond_bool = self.emit_to_bool(cond_v, cond_ty);
        self.builder.ins().brif(cond_bool, body, &[], exit, &[]);

        let pre_body_vars = self.vars.clone();
        self.builder.switch_to_block(body);
        self.builder.seal_block(body);
        self.loops.push(LoopTargets {
            continue_block: header,
            break_block: exit,
        });
        self.terminated = false;
        for s in &w.body {
            if self.terminated {
                break;
            }
            self.compile_stmt(s)?;
        }
        self.loops.pop();
        if !self.terminated {
            self.builder.ins().jump(header, &[]);
        }

        self.builder.seal_block(header);
        self.builder.switch_to_block(exit);
        self.builder.seal_block(exit);
        self.vars = pre_body_vars;
        self.terminated = false;
        Ok(())
    }

    fn compile_for(&mut self, f: &ast::StmtFor) -> Result<(), Vec<Diagnostic>> {
        let offset = f.range.start().to_usize();
        if !f.orelse.is_empty() {
            return Err(self.err(
                offset,
                "PYOPT-CTL03",
                "`for ... else:` clauses are not supported in v1",
            ));
        }
        let target_name = match f.target.as_ref() {
            Expr::Name(n) => n.id.as_str(),
            _ => {
                return Err(self.err(
                    offset,
                    "PYOPT-FOR01",
                    "`for` loop target must be a single variable name in v1",
                ));
            }
        };

        // Case 1: `for i in range(...)`
        if let Expr::Call(call) = f.iter.as_ref() {
            if matches!(call.func.as_ref(), Expr::Name(n) if n.id.as_str() == "range") {
                return self.compile_for_range(target_name, &call.args, &f.body, offset);
            }
        }

        // Case 2: `for x in buf:` where `buf` is BufInt or BufFloat
        if let Expr::Name(buf_name) = f.iter.as_ref() {
            if let Some(VarStorage::Buffer { ptr, len, ty }) = self.vars.get(buf_name.id.as_str()).copied() {
                return self.compile_for_buffer(target_name, ptr, len, ty, &f.body, offset);
            }
        }

        Err(self.err(
            offset,
            "PYOPT-FOR02",
            "`for` loop iterable must be `range(...)` or a typed buffer (`list[int]` / `list[float]`) in v1",
        ))
    }

    fn compile_for_range(
        &mut self,
        var_name: &str,
        args: &[Expr],
        body_stmts: &[Stmt],
        offset: usize,
    ) -> Result<(), Vec<Diagnostic>> {
        let (start_v, stop_v, step_v) = match args.len() {
            1 => {
                let z = self.builder.ins().iconst(types::I64, 0);
                let (s, ty) = self.compile_expr(&args[0])?;
                let s = self.coerce_scalar(s, ty, PyType::Int, offset)?;
                let one = self.builder.ins().iconst(types::I64, 1);
                (z, s, one)
            }
            2 => {
                let (a, ta) = self.compile_expr(&args[0])?;
                let a = self.coerce_scalar(a, ta, PyType::Int, offset)?;
                let (b, tb) = self.compile_expr(&args[1])?;
                let b = self.coerce_scalar(b, tb, PyType::Int, offset)?;
                let one = self.builder.ins().iconst(types::I64, 1);
                (a, b, one)
            }
            3 => {
                let (a, ta) = self.compile_expr(&args[0])?;
                let a = self.coerce_scalar(a, ta, PyType::Int, offset)?;
                let (b, tb) = self.compile_expr(&args[1])?;
                let b = self.coerce_scalar(b, tb, PyType::Int, offset)?;
                let (c, tc) = self.compile_expr(&args[2])?;
                let c = self.coerce_scalar(c, tc, PyType::Int, offset)?;
                (a, b, c)
            }
            _ => return Err(self.err(offset, "PYOPT-FOR03", "`range()` takes 1 to 3 integer arguments")),
        };

        // Guard against range(..., step=0) which would otherwise infinite-loop without the GIL.
        let zero_init = self.builder.ins().iconst(types::I64, 0);
        let step_is_zero = self.builder.ins().icmp(IntCC::Equal, step_v, zero_init);
        let step_zero_trap = self.builder.create_block();
        let loop_init = self.builder.create_block();
        self.builder
            .ins()
            .brif(step_is_zero, step_zero_trap, &[], loop_init, &[]);

        self.builder.switch_to_block(step_zero_trap);
        self.builder.seal_block(step_zero_trap);
        self.emit_trap_and_return(pyoptc_rt::RT_ERR_RANGE_STEP);

        self.builder.switch_to_block(loop_init);
        self.builder.seal_block(loop_init);

        // Use an internal hidden counter variable so reassigning `var_name` inside the loop body
        // cannot corrupt the range() trip count or cause an infinite loop.
        let counter_var = self.builder.declare_var(types::I64);
        self.builder.def_var(counter_var, start_v);
        self.declare_or_assign(var_name, start_v, PyType::Int, offset)?;

        let header = self.builder.create_block();
        let body = self.builder.create_block();
        let step_block = self.builder.create_block();
        let exit = self.builder.create_block();

        self.builder.ins().jump(header, &[]);
        self.builder.switch_to_block(header);

        let cur = self.builder.use_var(counter_var);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let step_pos = self.builder.ins().icmp(IntCC::SignedGreaterThan, step_v, zero);
        let cond_pos = self.builder.ins().icmp(IntCC::SignedLessThan, cur, stop_v);
        let cond_neg = self.builder.ins().icmp(IntCC::SignedGreaterThan, cur, stop_v);
        let cond = self.builder.ins().select(step_pos, cond_pos, cond_neg);
        self.builder.ins().brif(cond, body, &[], exit, &[]);

        let pre_body_vars = self.vars.clone();
        self.builder.switch_to_block(body);
        self.builder.seal_block(body);
        self.declare_or_assign(var_name, cur, PyType::Int, offset)?;
        self.loops.push(LoopTargets {
            continue_block: step_block,
            break_block: exit,
        });
        self.terminated = false;
        for s in body_stmts {
            if self.terminated {
                break;
            }
            self.compile_stmt(s)?;
        }
        self.loops.pop();
        if !self.terminated {
            self.builder.ins().jump(step_block, &[]);
        }

        self.builder.switch_to_block(step_block);
        self.builder.seal_block(step_block);
        let cur2 = self.builder.use_var(counter_var);
        let next = self.builder.ins().iadd(cur2, step_v);
        self.builder.def_var(counter_var, next);
        // Guard against signed i64 wraparound (e.g. range(0, i64::MAX, 2)) looping forever.
        let zero2 = self.builder.ins().iconst(types::I64, 0);
        let step_pos2 = self.builder.ins().icmp(IntCC::SignedGreaterThan, step_v, zero2);
        let wrapped_pos = self.builder.ins().icmp(IntCC::SignedLessThan, next, cur2);
        let wrapped_neg = self.builder.ins().icmp(IntCC::SignedGreaterThan, next, cur2);
        let wrapped = self.builder.ins().select(step_pos2, wrapped_pos, wrapped_neg);
        self.builder.ins().brif(wrapped, exit, &[], header, &[]);

        self.builder.seal_block(header);
        self.builder.switch_to_block(exit);
        self.builder.seal_block(exit);
        self.vars = pre_body_vars;
        self.terminated = false;
        Ok(())
    }

    fn compile_for_buffer(
        &mut self,
        elem_name: &str,
        ptr_var: Variable,
        len_var: Variable,
        buf_ty: PyType,
        body_stmts: &[Stmt],
        offset: usize,
    ) -> Result<(), Vec<Diagnostic>> {
        let elem_ty = buf_ty.element_type().unwrap();
        let idx_var = self.builder.declare_var(types::I64);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.builder.def_var(idx_var, zero);

        // Pre-declare element variable before loop so it's visible inside body
        let init_elem = match elem_ty {
            PyType::Int => self.builder.ins().iconst(types::I64, 0),
            PyType::Float => self.builder.ins().f64const(0.0),
            _ => unreachable!(),
        };
        self.declare_or_assign(elem_name, init_elem, elem_ty, offset)?;

        // Validate buffer once before loop: if len > 0, base_ptr must be non-null and len <= MAX_BUF_ELEMS.
        let init_len = self.builder.use_var(len_var);
        let init_ptr = self.builder.use_var(ptr_var);
        let ptr_zero = self.builder.ins().iconst(self.ptr_type, 0);
        let max_elems = self.builder.ins().iconst(types::I64, MAX_BUF_ELEMS);
        let len_pos = self.builder.ins().icmp(IntCC::SignedGreaterThan, init_len, zero);
        let ptr_is_null = self.builder.ins().icmp(IntCC::Equal, init_ptr, ptr_zero);
        let len_too_big = self.builder.ins().icmp(IntCC::SignedGreaterThan, init_len, max_elems);
        let bad_buf = self.builder.ins().bor(ptr_is_null, len_too_big);
        let invalid_nonempty = self.builder.ins().band(len_pos, bad_buf);

        let buf_trap = self.builder.create_block();
        let header = self.builder.create_block();
        let body = self.builder.create_block();
        let step_block = self.builder.create_block();
        let exit = self.builder.create_block();

        self.builder.ins().brif(invalid_nonempty, buf_trap, &[], header, &[]);

        self.builder.switch_to_block(buf_trap);
        self.builder.seal_block(buf_trap);
        self.emit_trap_and_return(pyoptc_rt::RT_ERR_INDEX);

        self.builder.switch_to_block(header);

        let idx = self.builder.use_var(idx_var);
        let len = self.builder.use_var(len_var);
        let cond = self.builder.ins().icmp(IntCC::SignedLessThan, idx, len);
        self.builder.ins().brif(cond, body, &[], exit, &[]);

        let pre_body_vars = self.vars.clone();
        self.builder.switch_to_block(body);
        self.builder.seal_block(body);

        // Load contiguous element: *(ptr + idx * 8), proven non-null and in-bounds (0 <= idx < len <= MAX_BUF_ELEMS)
        let base_ptr = self.builder.use_var(ptr_var);
        let byte_off = self.builder.ins().ishl_imm_u(idx, 3); // * 8 bytes (i64/f64)
        let addr = self.builder.ins().iadd(base_ptr, byte_off);
        let trusted = MemFlagsData::trusted();
        let val = match elem_ty {
            PyType::Int => self.builder.ins().load(types::I64, trusted, addr, 0),
            PyType::Float => self.builder.ins().load(types::F64, trusted, addr, 0),
            _ => unreachable!(),
        };
        self.declare_or_assign(elem_name, val, elem_ty, offset)?;

        self.loops.push(LoopTargets {
            continue_block: step_block,
            break_block: exit,
        });
        self.terminated = false;
        for s in body_stmts {
            if self.terminated {
                break;
            }
            self.compile_stmt(s)?;
        }
        self.loops.pop();
        if !self.terminated {
            self.builder.ins().jump(step_block, &[]);
        }

        self.builder.switch_to_block(step_block);
        self.builder.seal_block(step_block);
        let idx2 = self.builder.use_var(idx_var);
        let next = self.builder.ins().iadd_imm_s(idx2, 1);
        self.builder.def_var(idx_var, next);
        self.builder.ins().jump(header, &[]);

        self.builder.seal_block(header);
        self.builder.switch_to_block(exit);
        self.builder.seal_block(exit);
        self.vars = pre_body_vars;
        self.terminated = false;
        Ok(())
    }

    fn load_scalar_var(&mut self, name: &str, offset: usize) -> Result<(Value, PyType), Vec<Diagnostic>> {
        match self.vars.get(name).copied() {
            Some(VarStorage::Scalar { var, ty }) => Ok((self.builder.use_var(var), ty)),
            Some(VarStorage::Buffer { .. }) => Err(self.err(
                offset,
                "PYOPT-TYPE04",
                format!("buffer `{}` cannot be used as a scalar value", name),
            )),
            None => Err(self.err(offset, "PYOPT-NAME01", format!("undefined variable `{}`", name))),
        }
    }

    /// Compute a bounds-, null-, and shift-overflow-checked element address `base_ptr + (norm_idx << 3)`.
    /// Traps with `RT_ERR_INDEX` and returns early on any out-of-bounds or invalid-buffer access.
    fn emit_checked_buffer_addr(
        &mut self,
        ptr_v: Variable,
        len_v: Variable,
        idx: Value,
    ) -> Value {
        let len = self.builder.use_var(len_v);
        let base_ptr = self.builder.use_var(ptr_v);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let max_elems = self.builder.ins().iconst(types::I64, MAX_BUF_ELEMS);
        let ptr_zero = self.builder.ins().iconst(self.ptr_type, 0);

        // Normalize negative indices (Python semantics: xs[-1] == xs[len - 1])
        let is_neg = self.builder.ins().icmp(IntCC::SignedLessThan, idx, zero);
        let wrapped = self.builder.ins().iadd(idx, len);
        let norm_idx = self.builder.ins().select(is_neg, wrapped, idx);

        // Require: base_ptr != null, 0 < len <= MAX_BUF_ELEMS, and 0 <= norm_idx < len (unsigned).
        let len_pos = self.builder.ins().icmp(IntCC::SignedGreaterThan, len, zero);
        let len_cap = self.builder.ins().icmp(IntCC::SignedLessThanOrEqual, len, max_elems);
        let ptr_nz = self.builder.ins().icmp(IntCC::NotEqual, base_ptr, ptr_zero);
        let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, norm_idx, len);
        let ok1 = self.builder.ins().band(len_pos, len_cap);
        let ok2 = self.builder.ins().band(ptr_nz, in_bounds);
        let all_ok = self.builder.ins().band(ok1, ok2);

        let ok_block = self.builder.create_block();
        let trap_block = self.builder.create_block();
        self.builder.ins().brif(all_ok, ok_block, &[], trap_block, &[]);

        self.builder.switch_to_block(trap_block);
        self.builder.seal_block(trap_block);
        self.emit_trap_and_return(pyoptc_rt::RT_ERR_INDEX);

        self.builder.switch_to_block(ok_block);
        self.builder.seal_block(ok_block);

        let byte_off = self.builder.ins().ishl_imm_u(norm_idx, 3);
        self.builder.ins().iadd(base_ptr, byte_off)
    }

    fn compile_buffer_load(&mut self, sub: &ast::ExprSubscript) -> Result<(Value, PyType), Vec<Diagnostic>> {
        let offset = sub.range.start().to_usize();
        let buf_name = match sub.value.as_ref() {
            Expr::Name(n) => n.id.as_str(),
            _ => return Err(self.err(offset, "PYOPT-BUF01", "subscript base must be a buffer variable")),
        };
        let (ptr_v, len_v, buf_ty) = match self.vars.get(buf_name).copied() {
            Some(VarStorage::Buffer { ptr, len, ty }) => (ptr, len, ty),
            _ => return Err(self.err(offset, "PYOPT-BUF02", format!("`{}` is not a typed buffer", buf_name))),
        };
        let (idx_raw, idx_ty) = self.compile_expr(&sub.slice)?;
        let idx = self.coerce_scalar(idx_raw, idx_ty, PyType::Int, offset)?;
        let addr = self.emit_checked_buffer_addr(ptr_v, len_v, idx);
        match buf_ty {
            PyType::BufInt => Ok((
                self.builder.ins().load(types::I64, MemFlagsData::new(), addr, 0),
                PyType::Int,
            )),
            PyType::BufFloat => Ok((
                self.builder.ins().load(types::F64, MemFlagsData::new(), addr, 0),
                PyType::Float,
            )),
            _ => unreachable!(),
        }
    }

    fn compile_buffer_store(
        &mut self,
        sub: &ast::ExprSubscript,
        val: Value,
        val_ty: PyType,
    ) -> Result<(), Vec<Diagnostic>> {
        let offset = sub.range.start().to_usize();
        let buf_name = match sub.value.as_ref() {
            Expr::Name(n) => n.id.as_str(),
            _ => return Err(self.err(offset, "PYOPT-BUF01", "subscript base must be a buffer variable")),
        };
        let (ptr_v, len_v, buf_ty) = match self.vars.get(buf_name).copied() {
            Some(VarStorage::Buffer { ptr, len, ty }) => (ptr, len, ty),
            _ => return Err(self.err(offset, "PYOPT-BUF02", format!("`{}` is not a typed buffer", buf_name))),
        };
        let elem_ty = buf_ty.element_type().unwrap();
        let coerced = self.coerce_scalar(val, val_ty, elem_ty, offset)?;
        let (idx_raw, idx_ty) = self.compile_expr(&sub.slice)?;
        let idx = self.coerce_scalar(idx_raw, idx_ty, PyType::Int, offset)?;
        let addr = self.emit_checked_buffer_addr(ptr_v, len_v, idx);
        self.builder.ins().store(MemFlagsData::new(), coerced, addr, 0);
        Ok(())
    }

    /// Lower `xs[idx_expr] <op>= rhs` evaluating `idx_expr` and bounds check exactly once.
    fn compile_buffer_augassign(
        &mut self,
        sub: &ast::ExprSubscript,
        op: &Operator,
        rhs_expr: &Expr,
        offset: usize,
    ) -> Result<(), Vec<Diagnostic>> {
        let buf_name = match sub.value.as_ref() {
            Expr::Name(n) => n.id.as_str(),
            _ => {
                return Err(self.err(
                    offset,
                    "PYOPT-BUF01",
                    "subscript base must be a buffer variable",
                ));
            }
        };
        let (ptr_v, len_v, buf_ty) = match self.vars.get(buf_name).copied() {
            Some(VarStorage::Buffer { ptr, len, ty }) => (ptr, len, ty),
            _ => {
                return Err(self.err(
                    offset,
                    "PYOPT-BUF02",
                    format!("`{}` is not a typed buffer", buf_name),
                ));
            }
        };
        let elem_ty = buf_ty.element_type().unwrap();
        let (idx_raw, idx_ty) = self.compile_expr(&sub.slice)?;
        let idx = self.coerce_scalar(idx_raw, idx_ty, PyType::Int, offset)?;
        let addr = self.emit_checked_buffer_addr(ptr_v, len_v, idx);
        let lhs_v = match buf_ty {
            PyType::BufInt => self.builder.ins().load(types::I64, MemFlagsData::new(), addr, 0),
            PyType::BufFloat => self.builder.ins().load(types::F64, MemFlagsData::new(), addr, 0),
            _ => unreachable!(),
        };
        let (rhs_v, rhs_ty) = self.compile_expr(rhs_expr)?;
        let (res_v, res_ty) = self.compile_binop_vals(op, lhs_v, elem_ty, rhs_v, rhs_ty, offset)?;
        let coerced = self.coerce_scalar(res_v, res_ty, elem_ty, offset)?;
        self.builder.ins().store(MemFlagsData::new(), coerced, addr, 0);
        Ok(())
    }

    fn compile_expr(&mut self, expr: &Expr) -> Result<(Value, PyType), Vec<Diagnostic>> {
        if self.depth >= MAX_AST_DEPTH {
            return Err(self.err(
                expr.range().start().to_usize(),
                "PYOPT-DEPTH01",
                "AST nesting depth exceeds maximum supported limit (256)",
            ));
        }
        self.depth += 1;
        let result = self.compile_expr_inner(expr);
        self.depth -= 1;
        result
    }

    fn compile_expr_inner(&mut self, expr: &Expr) -> Result<(Value, PyType), Vec<Diagnostic>> {
        let offset = expr.range().start().to_usize();
        match expr {
            Expr::Constant(c) => match &c.value {
                Constant::Int(bigint) => {
                    let v: i64 = bigint.try_into().map_err(|_| {
                        self.err(
                            offset,
                            "PYOPT-INT01",
                            "integer literal exceeds 64-bit signed range in v1",
                        )
                    })?;
                    Ok((self.builder.ins().iconst(types::I64, v), PyType::Int))
                }
                Constant::Float(f) => Ok((self.builder.ins().f64const(*f), PyType::Float)),
                Constant::Bool(b) => Ok((
                    self.builder.ins().iconst(types::I8, if *b { 1 } else { 0 }),
                    PyType::Bool,
                )),
                _ => Err(self.err(
                    offset,
                    "PYOPT-BOX02",
                    "non-numeric constant (e.g. str/bytes/None) not supported as scalar in v1",
                )),
            },
            Expr::Name(n) => self.load_scalar_var(n.id.as_str(), offset),
            Expr::Subscript(sub) => self.compile_buffer_load(sub),
            Expr::UnaryOp(u) => {
                let (v, ty) = self.compile_expr(&u.operand)?;
                match u.op {
                    UnaryOp::USub => match ty {
                        PyType::Int => Ok((self.builder.ins().ineg(v), PyType::Int)),
                        PyType::Float => Ok((self.builder.ins().fneg(v), PyType::Float)),
                        PyType::Bool => {
                            let iv = self.builder.ins().uextend(types::I64, v);
                            Ok((self.builder.ins().ineg(iv), PyType::Int))
                        }
                        _ => Err(self.err(offset, "PYOPT-OP01", "invalid unary `-` operand")),
                    },
                    UnaryOp::UAdd => Ok((v, ty)),
                    UnaryOp::Not => {
                        let b = self.emit_to_bool(v, ty);
                        let zero = self.builder.ins().iconst(types::I8, 0);
                        let inv = self.builder.ins().icmp(IntCC::Equal, b, zero);
                        Ok((inv, PyType::Bool))
                    }
                    UnaryOp::Invert => {
                        let iv = self.coerce_scalar(v, ty, PyType::Int, offset)?;
                        Ok((self.builder.ins().bnot(iv), PyType::Int))
                    }
                }
            }
            Expr::BinOp(b) => {
                let (lv, lt) = self.compile_expr(&b.left)?;
                let (rv, rt) = self.compile_expr(&b.right)?;
                self.compile_binop_vals(&b.op, lv, lt, rv, rt, offset)
            }
            Expr::Compare(cmp) => {
                let (mut cur_v, mut cur_t) = self.compile_expr(&cmp.left)?;
                if cmp.ops.len() == 1 {
                    let (rv, rt) = self.compile_expr(&cmp.comparators[0])?;
                    let c = self.compile_single_cmp(&cmp.ops[0], cur_v, cur_t, rv, rt, offset)?;
                    return Ok((c, PyType::Bool));
                }
                // Short-circuit chained comparison (`a < b < c`): only evaluate later comparators if prior held.
                let res_var = self.builder.declare_var(types::I8);
                let done_block = self.builder.create_block();
                for (i, (op, right_expr)) in cmp.ops.iter().zip(cmp.comparators.iter()).enumerate() {
                    let (rv, rt) = self.compile_expr(right_expr)?;
                    let c = self.compile_single_cmp(op, cur_v, cur_t, rv, rt, offset)?;
                    self.builder.def_var(res_var, c);
                    if i + 1 < cmp.ops.len() {
                        let next_block = self.builder.create_block();
                        self.builder.ins().brif(c, next_block, &[], done_block, &[]);
                        self.builder.switch_to_block(next_block);
                        self.builder.seal_block(next_block);
                        cur_v = rv;
                        cur_t = rt;
                    } else {
                        self.builder.ins().jump(done_block, &[]);
                    }
                }
                self.builder.switch_to_block(done_block);
                self.builder.seal_block(done_block);
                Ok((self.builder.use_var(res_var), PyType::Bool))
            }
            Expr::BoolOp(bo) => {
                let is_and = matches!(bo.op, BoolOp::And);
                let res_var = self.builder.declare_var(types::I8);
                let done_block = self.builder.create_block();
                for (i, val_expr) in bo.values.iter().enumerate() {
                    let (v, t) = self.compile_expr(val_expr)?;
                    let b = self.emit_to_bool(v, t);
                    self.builder.def_var(res_var, b);
                    if i + 1 < bo.values.len() {
                        let next_block = self.builder.create_block();
                        if is_and {
                            self.builder.ins().brif(b, next_block, &[], done_block, &[]);
                        } else {
                            self.builder.ins().brif(b, done_block, &[], next_block, &[]);
                        }
                        self.builder.switch_to_block(next_block);
                        self.builder.seal_block(next_block);
                    } else {
                        self.builder.ins().jump(done_block, &[]);
                    }
                }
                self.builder.switch_to_block(done_block);
                self.builder.seal_block(done_block);
                Ok((self.builder.use_var(res_var), PyType::Bool))
            }
            Expr::IfExp(ie) => {
                // Short-circuit lowering: only evaluate the selected branch.
                let (cond_v, cond_t) = self.compile_expr(&ie.test)?;
                let cond_b = self.emit_to_bool(cond_v, cond_t);

                let then_block = self.builder.create_block();
                let then_tail = self.builder.create_block();
                let else_block = self.builder.create_block();
                let else_tail = self.builder.create_block();
                let merge_block = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(cond_b, then_block, &[], else_block, &[]);

                self.builder.switch_to_block(then_block);
                self.builder.seal_block(then_block);
                let (tv, tt) = self.compile_expr(&ie.body)?;
                self.builder.ins().jump(then_tail, &[]);

                self.builder.switch_to_block(else_block);
                self.builder.seal_block(else_block);
                let (ev, et) = self.compile_expr(&ie.orelse)?;
                self.builder.ins().jump(else_tail, &[]);

                if !tt.is_numeric() || !et.is_numeric() {
                    return Err(self.err(
                        offset,
                        "PYOPT-CAST01",
                        "conditional expression branches must be numeric or bool values in v1",
                    ));
                }
                let out_ty = if tt == PyType::Float || et == PyType::Float {
                    PyType::Float
                } else if tt == PyType::Int || et == PyType::Int {
                    PyType::Int
                } else {
                    PyType::Bool
                };
                self.builder
                    .append_block_param(merge_block, cl_scalar_type(out_ty));

                self.builder.switch_to_block(then_tail);
                self.builder.seal_block(then_tail);
                let tv_c = self.coerce_scalar(tv, tt, out_ty, offset)?;
                self.builder.ins().jump(merge_block, &[tv_c.into()]);

                self.builder.switch_to_block(else_tail);
                self.builder.seal_block(else_tail);
                let ev_c = self.coerce_scalar(ev, et, out_ty, offset)?;
                self.builder.ins().jump(merge_block, &[ev_c.into()]);

                self.builder.switch_to_block(merge_block);
                self.builder.seal_block(merge_block);
                Ok((self.builder.block_params(merge_block)[0], out_ty))
            }
            Expr::Call(call) => self.compile_call(call),
            _ => Err(self.err(
                offset,
                "PYOPT-UNSUP02",
                "expression kind not yet supported in v1 static subset",
            )),
        }
    }

    fn compile_binop_vals(
        &mut self,
        op: &Operator,
        lv: Value,
        lt: PyType,
        rv: Value,
        rt: PyType,
        offset: usize,
    ) -> Result<(Value, PyType), Vec<Diagnostic>> {
        // True division `/` always produces float in Python and traps on 0.0
        if matches!(op, Operator::Div) {
            let lf = self.coerce_scalar(lv, lt, PyType::Float, offset)?;
            let rf = self.coerce_scalar(rv, rt, PyType::Float, offset)?;
            let zero_f = self.builder.ins().f64const(0.0);
            let is_zero = self.builder.ins().fcmp(FloatCC::Equal, rf, zero_f);
            let zero_trap = self.builder.create_block();
            let div_ok = self.builder.create_block();
            self.builder
                .ins()
                .brif(is_zero, zero_trap, &[], div_ok, &[]);

            self.builder.switch_to_block(zero_trap);
            self.builder.seal_block(zero_trap);
            self.emit_trap_and_return(pyoptc_rt::RT_ERR_ZERO_DIV);

            self.builder.switch_to_block(div_ok);
            self.builder.seal_block(div_ok);
            return Ok((self.builder.ins().fdiv(lf, rf), PyType::Float));
        }

        let is_float = lt == PyType::Float || rt == PyType::Float;
        if is_float {
            let lf = self.coerce_scalar(lv, lt, PyType::Float, offset)?;
            let rf = self.coerce_scalar(rv, rt, PyType::Float, offset)?;
            let res = match op {
                Operator::Add => self.builder.ins().fadd(lf, rf),
                Operator::Sub => self.builder.ins().fsub(lf, rf),
                Operator::Mult => self.builder.ins().fmul(lf, rf),
                Operator::FloorDiv => {
                    let zero_f = self.builder.ins().f64const(0.0);
                    let is_zero = self.builder.ins().fcmp(FloatCC::Equal, rf, zero_f);
                    let zero_trap = self.builder.create_block();
                    let div_ok = self.builder.create_block();
                    self.builder
                        .ins()
                        .brif(is_zero, zero_trap, &[], div_ok, &[]);

                    self.builder.switch_to_block(zero_trap);
                    self.builder.seal_block(zero_trap);
                    self.emit_trap_and_return(pyoptc_rt::RT_ERR_ZERO_DIV);

                    self.builder.switch_to_block(div_ok);
                    self.builder.seal_block(div_ok);
                    let q = self.builder.ins().fdiv(lf, rf);
                    self.builder.ins().floor(q)
                }
                _ => {
                    return Err(self.err(
                        offset,
                        "PYOPT-OP02",
                        "binary operator not supported for float operands in v1",
                    ));
                }
            };
            return Ok((res, PyType::Float));
        }

        // Integer path (i64)
        let li = self.coerce_scalar(lv, lt, PyType::Int, offset)?;
        let ri = self.coerce_scalar(rv, rt, PyType::Int, offset)?;
        let res = match op {
            Operator::Add => self.builder.ins().iadd(li, ri),
            Operator::Sub => self.builder.ins().isub(li, ri),
            Operator::Mult => self.builder.ins().imul(li, ri),
            Operator::FloorDiv | Operator::Mod => {
                // Guard against hardware SIGFPE on (b == 0) and (i64::MIN, -1).
                let zero = self.builder.ins().iconst(types::I64, 0);
                let b_is_zero = self.builder.ins().icmp(IntCC::Equal, ri, zero);
                let zero_trap = self.builder.create_block();
                let check_ovf = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(b_is_zero, zero_trap, &[], check_ovf, &[]);

                self.builder.switch_to_block(zero_trap);
                self.builder.seal_block(zero_trap);
                self.emit_trap_and_return(pyoptc_rt::RT_ERR_ZERO_DIV);

                self.builder.switch_to_block(check_ovf);
                self.builder.seal_block(check_ovf);
                let min_i64 = self.builder.ins().iconst(types::I64, i64::MIN);
                let neg_one = self.builder.ins().iconst(types::I64, -1);
                let is_min = self.builder.ins().icmp(IntCC::Equal, li, min_i64);
                let is_neg1 = self.builder.ins().icmp(IntCC::Equal, ri, neg_one);
                let is_ovf = self.builder.ins().band(is_min, is_neg1);
                let ovf_trap = self.builder.create_block();
                let div_ok = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(is_ovf, ovf_trap, &[], div_ok, &[]);

                self.builder.switch_to_block(ovf_trap);
                self.builder.seal_block(ovf_trap);
                self.emit_trap_and_return(pyoptc_rt::RT_ERR_OVERFLOW);

                self.builder.switch_to_block(div_ok);
                self.builder.seal_block(div_ok);
                let zero_ok = self.builder.ins().iconst(types::I64, 0);
                if matches!(op, Operator::FloorDiv) {
                    let q = self.builder.ins().sdiv(li, ri);
                    let r = self.builder.ins().srem(li, ri);
                    let r_nz = self.builder.ins().icmp(IntCC::NotEqual, r, zero_ok);
                    let diff_sign = self.builder.ins().bxor(r, ri);
                    let neg_sign =
                        self.builder.ins().icmp(IntCC::SignedLessThan, diff_sign, zero_ok);
                    let needs_fix = self.builder.ins().band(r_nz, neg_sign);
                    let q_minus_1 = self.builder.ins().iadd_imm_s(q, -1);
                    self.builder.ins().select(needs_fix, q_minus_1, q)
                } else {
                    let r = self.builder.ins().srem(li, ri);
                    let r_nz = self.builder.ins().icmp(IntCC::NotEqual, r, zero_ok);
                    let diff_sign = self.builder.ins().bxor(r, ri);
                    let neg_sign =
                        self.builder.ins().icmp(IntCC::SignedLessThan, diff_sign, zero_ok);
                    let needs_fix = self.builder.ins().band(r_nz, neg_sign);
                    let r_plus_b = self.builder.ins().iadd(r, ri);
                    self.builder.ins().select(needs_fix, r_plus_b, r)
                }
            }
            Operator::Pow => {
                let fref = self.module.declare_func_in_func(self.rt.pow_i64, self.builder.func);
                let call = self.builder.ins().call(fref, &[li, ri]);
                let pow_val = self.builder.inst_results(call)[0];
                let has_err_ref = self
                    .module
                    .declare_func_in_func(self.rt.has_error, self.builder.func);
                let err_call = self.builder.ins().call(has_err_ref, &[]);
                let has_err = self.builder.inst_results(err_call)[0];
                let trap_blk = self.builder.create_block();
                let ok_blk = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(has_err, trap_blk, &[], ok_blk, &[]);

                self.builder.switch_to_block(trap_blk);
                self.builder.seal_block(trap_blk);
                self.emit_sentinel_return();

                self.builder.switch_to_block(ok_blk);
                self.builder.seal_block(ok_blk);
                pow_val
            }
            Operator::BitAnd => self.builder.ins().band(li, ri),
            Operator::BitOr => self.builder.ins().bor(li, ri),
            Operator::BitXor => self.builder.ins().bxor(li, ri),
            Operator::LShift | Operator::RShift => {
                let zero = self.builder.ins().iconst(types::I64, 0);
                let neg_shift = self.builder.ins().icmp(IntCC::SignedLessThan, ri, zero);
                let neg_trap = self.builder.create_block();
                let non_neg = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(neg_shift, neg_trap, &[], non_neg, &[]);

                self.builder.switch_to_block(neg_trap);
                self.builder.seal_block(neg_trap);
                self.emit_trap_and_return(pyoptc_rt::RT_ERR_VALUE);

                self.builder.switch_to_block(non_neg);
                self.builder.seal_block(non_neg);
                let max_shift = self.builder.ins().iconst(types::I64, 64);
                let ge_64 = self
                    .builder
                    .ins()
                    .icmp(IntCC::SignedGreaterThanOrEqual, ri, max_shift);
                let ovf_blk = self.builder.create_block();
                let norm_blk = self.builder.create_block();
                let done_blk = self.builder.create_block();
                self.builder.append_block_param(done_blk, types::I64);
                self.builder
                    .ins()
                    .brif(ge_64, ovf_blk, &[], norm_blk, &[]);

                self.builder.switch_to_block(ovf_blk);
                self.builder.seal_block(ovf_blk);
                let sat_val = if matches!(op, Operator::LShift) {
                    self.builder.ins().iconst(types::I64, 0)
                } else {
                    self.builder.ins().sshr_imm_s(li, 63)
                };
                self.builder.ins().jump(done_blk, &[sat_val.into()]);

                self.builder.switch_to_block(norm_blk);
                self.builder.seal_block(norm_blk);
                let shifted = if matches!(op, Operator::LShift) {
                    self.builder.ins().ishl(li, ri)
                } else {
                    self.builder.ins().sshr(li, ri)
                };
                self.builder.ins().jump(done_blk, &[shifted.into()]);

                self.builder.switch_to_block(done_blk);
                self.builder.seal_block(done_blk);
                self.builder.block_params(done_blk)[0]
            }
            _ => {
                return Err(self.err(
                    offset,
                    "PYOPT-OP03",
                    "unsupported binary operator in v1",
                ));
            }
        };
        Ok((res, PyType::Int))
    }

    fn compile_single_cmp(
        &mut self,
        op: &CmpOp,
        lv: Value,
        lt: PyType,
        rv: Value,
        rt: PyType,
        offset: usize,
    ) -> Result<Value, Vec<Diagnostic>> {
        if lt == PyType::Float || rt == PyType::Float {
            let lf = self.coerce_scalar(lv, lt, PyType::Float, offset)?;
            let rf = self.coerce_scalar(rv, rt, PyType::Float, offset)?;
            let cc = match op {
                CmpOp::Eq => FloatCC::Equal,
                CmpOp::NotEq => FloatCC::NotEqual,
                CmpOp::Lt => FloatCC::LessThan,
                CmpOp::LtE => FloatCC::LessThanOrEqual,
                CmpOp::Gt => FloatCC::GreaterThan,
                CmpOp::GtE => FloatCC::GreaterThanOrEqual,
                _ => return Err(self.err(offset, "PYOPT-CMP01", "unsupported comparison operator")),
            };
            Ok(self.builder.ins().fcmp(cc, lf, rf))
        } else {
            let li = self.coerce_scalar(lv, lt, PyType::Int, offset)?;
            let ri = self.coerce_scalar(rv, rt, PyType::Int, offset)?;
            let cc = match op {
                CmpOp::Eq => IntCC::Equal,
                CmpOp::NotEq => IntCC::NotEqual,
                CmpOp::Lt => IntCC::SignedLessThan,
                CmpOp::LtE => IntCC::SignedLessThanOrEqual,
                CmpOp::Gt => IntCC::SignedGreaterThan,
                CmpOp::GtE => IntCC::SignedGreaterThanOrEqual,
                _ => return Err(self.err(offset, "PYOPT-CMP01", "unsupported comparison operator")),
            };
            Ok(self.builder.ins().icmp(cc, li, ri))
        }
    }

    fn compile_call(&mut self, call: &ast::ExprCall) -> Result<(Value, PyType), Vec<Diagnostic>> {
        let offset = call.range.start().to_usize();
        let callee_name = match call.func.as_ref() {
            Expr::Name(n) => n.id.as_str(),
            _ => {
                return Err(self.err(
                    offset,
                    "PYOPT-CALL01",
                    "only direct function calls are supported in v1",
                ));
            }
        };

        // Builtin intrinsics
        match callee_name {
            "len" => {
                if call.args.len() != 1 {
                    return Err(self.err(offset, "PYOPT-CALL02", "`len()` takes 1 argument"));
                }
                if let Expr::Name(n) = &call.args[0] {
                    if let Some(VarStorage::Buffer { len, .. }) = self.vars.get(n.id.as_str()).copied() {
                        return Ok((self.builder.use_var(len), PyType::Int));
                    }
                }
                return Err(self.err(offset, "PYOPT-CALL03", "`len()` requires a typed buffer argument"));
            }
            "abs" => {
                if call.args.len() != 1 {
                    return Err(self.err(offset, "PYOPT-CALL04", "`abs()` takes 1 argument"));
                }
                let (v, ty) = self.compile_expr(&call.args[0])?;
                return match ty {
                    PyType::Int => Ok((self.builder.ins().iabs(v), PyType::Int)),
                    PyType::Float => Ok((self.builder.ins().fabs(v), PyType::Float)),
                    _ => Err(self.err(offset, "PYOPT-CALL05", "`abs()` requires int or float")),
                };
            }
            "min" | "max" => {
                if call.args.len() != 2 {
                    return Err(self.err(offset, "PYOPT-CALL06", "`min`/`max` takes 2 arguments in v1"));
                }
                let (a, ta) = self.compile_expr(&call.args[0])?;
                let (b, tb) = self.compile_expr(&call.args[1])?;
                let is_min = callee_name == "min";
                if ta == PyType::Float || tb == PyType::Float {
                    let af = self.coerce_scalar(a, ta, PyType::Float, offset)?;
                    let bf = self.coerce_scalar(b, tb, PyType::Float, offset)?;
                    let res = if is_min {
                        self.builder.ins().fmin(af, bf)
                    } else {
                        self.builder.ins().fmax(af, bf)
                    };
                    return Ok((res, PyType::Float));
                } else {
                    let ai = self.coerce_scalar(a, ta, PyType::Int, offset)?;
                    let bi = self.coerce_scalar(b, tb, PyType::Int, offset)?;
                    let cc = if is_min {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::SignedGreaterThan
                    };
                    let cmp = self.builder.ins().icmp(cc, ai, bi);
                    return Ok((self.builder.ins().select(cmp, ai, bi), PyType::Int));
                }
            }
            "int" => {
                if call.args.len() != 1 {
                    return Err(self.err(offset, "PYOPT-CALL07", "`int()` takes 1 argument in v1"));
                }
                let (v, ty) = self.compile_expr(&call.args[0])?;
                let iv = self.coerce_scalar(v, ty, PyType::Int, offset)?;
                return Ok((iv, PyType::Int));
            }
            "float" => {
                if call.args.len() != 1 {
                    return Err(self.err(offset, "PYOPT-CALL08", "`float()` takes 1 argument in v1"));
                }
                let (v, ty) = self.compile_expr(&call.args[0])?;
                let fv = self.coerce_scalar(v, ty, PyType::Float, offset)?;
                return Ok((fv, PyType::Float));
            }
            _ => {}
        }

        // User-defined compiled function in the same module
        let (func_id, callee_sig) = self.declared.get(callee_name).cloned().ok_or_else(|| {
            self.err(
                offset,
                "PYOPT-CALL09",
                format!("unknown function `{}` (not defined in compiled module)", callee_name),
            )
        })?;

        if call.args.len() != callee_sig.params.len() {
            return Err(self.err(
                offset,
                "PYOPT-CALL10",
                format!(
                    "`{}` expects {} argument(s), got {}",
                    callee_name,
                    callee_sig.params.len(),
                    call.args.len()
                ),
            ));
        }

        let mut cl_args = Vec::new();
        for (arg_expr, param) in call.args.iter().zip(callee_sig.params.iter()) {
            if param.ty.is_buffer() {
                if let Expr::Name(n) = arg_expr {
                    if let Some(VarStorage::Buffer { ptr, len, ty }) = self.vars.get(n.id.as_str()).copied() {
                        if ty == param.ty {
                            cl_args.push(self.builder.use_var(ptr));
                            cl_args.push(self.builder.use_var(len));
                            continue;
                        }
                    }
                }
                return Err(self.err(
                    offset,
                    "PYOPT-CALL11",
                    format!("argument for `{}` must be a matching `{}` buffer", param.name, param.ty),
                ));
            } else {
                let (v, ty) = self.compile_expr(arg_expr)?;
                let coerced = self.coerce_scalar(v, ty, param.ty, offset)?;
                cl_args.push(coerced);
            }
        }

        // Guard native recursion depth before calling another compiled function.
        let enter_ref = self
            .module
            .declare_func_in_func(self.rt.enter_call, self.builder.func);
        let enter_inst = self.builder.ins().call(enter_ref, &[]);
        let rec_ovf = self.builder.inst_results(enter_inst)[0];
        let rec_trap = self.builder.create_block();
        let do_call = self.builder.create_block();
        self.builder
            .ins()
            .brif(rec_ovf, rec_trap, &[], do_call, &[]);

        self.builder.switch_to_block(rec_trap);
        self.builder.seal_block(rec_trap);
        self.emit_sentinel_return();

        self.builder.switch_to_block(do_call);
        self.builder.seal_block(do_call);
        let fref = self.module.declare_func_in_func(func_id, self.builder.func);
        let inst = self.builder.ins().call(fref, &cl_args);
        let ret_val = if callee_sig.ret == PyType::Void {
            self.builder.ins().iconst(types::I64, 0)
        } else {
            self.builder.inst_results(inst)[0]
        };
        let leave_ref = self
            .module
            .declare_func_in_func(self.rt.leave_call, self.builder.func);
        self.builder.ins().call(leave_ref, &[]);

        // Propagate any runtime trap raised inside the callee immediately instead of continuing with 0.
        let has_err_ref = self
            .module
            .declare_func_in_func(self.rt.has_error, self.builder.func);
        let err_call = self.builder.ins().call(has_err_ref, &[]);
        let has_err = self.builder.inst_results(err_call)[0];
        let prop_trap = self.builder.create_block();
        let cont_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(has_err, prop_trap, &[], cont_block, &[]);

        self.builder.switch_to_block(prop_trap);
        self.builder.seal_block(prop_trap);
        self.emit_sentinel_return();

        self.builder.switch_to_block(cont_block);
        self.builder.seal_block(cont_block);
        Ok((ret_val, callee_sig.ret))
    }

    fn coerce_scalar(
        &mut self,
        val: Value,
        from: PyType,
        to: PyType,
        offset: usize,
    ) -> Result<Value, Vec<Diagnostic>> {
        if from == to {
            return Ok(val);
        }
        match (from, to) {
            (PyType::Bool, PyType::Int) => Ok(self.builder.ins().uextend(types::I64, val)),
            (PyType::Int, PyType::Float) => Ok(self.builder.ins().fcvt_from_sint(types::F64, val)),
            (PyType::Bool, PyType::Float) => {
                let iv = self.builder.ins().uextend(types::I64, val);
                Ok(self.builder.ins().fcvt_from_sint(types::F64, iv))
            }
            (PyType::Float, PyType::Int) => {
                // Guard against NaN (`ValueError`) and +/-inf or out-of-range (`OverflowError`).
                // In IEEE 754 f64, -2^63 and +2^63 are exact; valid i64 range is [-2^63, 2^63).
                let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, val, val);
                let nan_trap = self.builder.create_block();
                let not_nan = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(is_nan, nan_trap, &[], not_nan, &[]);

                self.builder.switch_to_block(nan_trap);
                self.builder.seal_block(nan_trap);
                self.emit_trap_and_return(pyoptc_rt::RT_ERR_VALUE);

                self.builder.switch_to_block(not_nan);
                self.builder.seal_block(not_nan);
                let min_f = self.builder.ins().f64const(-9223372036854775808.0);
                let max_f = self.builder.ins().f64const(9223372036854775808.0);
                let too_low = self.builder.ins().fcmp(FloatCC::LessThan, val, min_f);
                let too_high = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, val, max_f);
                let out_of_range = self.builder.ins().bor(too_low, too_high);
                let ovf_trap = self.builder.create_block();
                let ok_blk = self.builder.create_block();
                self.builder
                    .ins()
                    .brif(out_of_range, ovf_trap, &[], ok_blk, &[]);

                self.builder.switch_to_block(ovf_trap);
                self.builder.seal_block(ovf_trap);
                self.emit_trap_and_return(pyoptc_rt::RT_ERR_OVERFLOW);

                self.builder.switch_to_block(ok_blk);
                self.builder.seal_block(ok_blk);
                Ok(self.builder.ins().fcvt_to_sint_sat(types::I64, val))
            }
            (PyType::Int | PyType::Float, PyType::Bool) => Ok(self.emit_to_bool(val, from)),
            _ => Err(self.err(
                offset,
                "PYOPT-CAST01",
                format!("cannot convert `{}` to `{}`", from, to),
            )),
        }
    }

    fn emit_to_bool(&mut self, val: Value, ty: PyType) -> Value {
        match ty {
            PyType::Bool => val,
            PyType::Int => {
                let z = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().icmp(IntCC::NotEqual, val, z)
            }
            PyType::Float => {
                let z = self.builder.ins().f64const(0.0);
                self.builder.ins().fcmp(FloatCC::NotEqual, val, z)
            }
            _ => self.builder.ins().iconst(types::I8, 0),
        }
    }
}

fn internal_err(msg: String) -> Diagnostic {
    Diagnostic {
        level: DiagLevel::Error,
        code: "PYOPT-INTERNAL",
        line: 1,
        col: 1,
        message: msg,
    }
}

#[cfg(test)]
mod tests {
    use std::mem;
    use crate::compile_source;

    #[test]
    fn compiles_and_runs_sum_squares_buffer() {
        let src = r#"
def sum_squares(xs: list[int]) -> int:
    total = 0
    for x in xs:
        total += x * x
    return total
"#;
        let engine = compile_source(src, "test.py").expect("compile");
        let ptr = engine.get_fn_ptr("sum_squares").unwrap();
        let f: extern "C" fn(*const i64, i64) -> i64 = unsafe { mem::transmute(ptr) };
        let data = [1i64, 2, 3, 4, 5];
        assert_eq!(f(data.as_ptr(), data.len() as i64), 55);
    }

    #[test]
    fn compiles_and_runs_dot_product_f64() {
        let src = r#"
def dot(a: list[float], b: list[float]) -> float:
    total = 0.0
    n = len(a)
    for i in range(n):
        total += a[i] * b[i]
    return total
"#;
        let engine = compile_source(src, "test.py").expect("compile");
        let ptr = engine.get_fn_ptr("dot").unwrap();
        let f: extern "C" fn(*const f64, i64, *const f64, i64) -> f64 =
            unsafe { mem::transmute(ptr) };
        let a = [1.5, 2.0, 3.0];
        let b = [2.0, 4.0, 5.0];
        assert!((f(a.as_ptr(), 3, b.as_ptr(), 3) - 26.0).abs() < 1e-12);
    }

    #[test]
    fn compiles_and_runs_fib_and_python_floordiv() {
        let src = r#"
def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def neg_divmod(a: int, b: int) -> int:
    return (a // b) * 100 + (a % b)
"#;
        let engine = compile_source(src, "test.py").expect("compile");
        let fib_fn: extern "C" fn(i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("fib").unwrap()) };
        assert_eq!(fib_fn(10), 55);

        let dm_fn: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("neg_divmod").unwrap()) };
        // Python: (-7 // 2) * 100 + (-7 % 2) == -400 + 1 == -399
        assert_eq!(dm_fn(-7, 2), -399);
    }

    #[test]
    fn traps_on_oob_and_null_buffer_access() {
        let src = r#"
def read_at(xs: list[int], idx: int) -> int:
    return xs[idx]

def write_at(xs: list[int], idx: int, val: int) -> None:
    xs[idx] = val

def sum_buf(xs: list[int]) -> int:
    total = 0
    for x in xs:
        total += x
    return total
"#;
        let engine = compile_source(src, "oob.py").expect("compile");
        let read_fn: extern "C" fn(*const i64, i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("read_at").unwrap()) };
        let write_fn: extern "C" fn(*mut i64, i64, i64, i64) =
            unsafe { mem::transmute(engine.get_fn_ptr("write_at").unwrap()) };
        let sum_fn: extern "C" fn(*const i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("sum_buf").unwrap()) };

        let mut data = vec![10i64, 20, 30];

        // Valid negative index
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(read_fn(data.as_ptr(), 3, -1), 30);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);

        // Positive OOB read
        assert_eq!(read_fn(data.as_ptr(), 3, 3), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_INDEX);

        // Negative OOB read
        assert_eq!(read_fn(data.as_ptr(), 3, -4), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_INDEX);

        // Null pointer with non-zero length
        assert_eq!(read_fn(std::ptr::null(), 5, 0), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_INDEX);

        // OOB write does not corrupt memory
        write_fn(data.as_mut_ptr(), 3, 99, 777);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_INDEX);
        assert_eq!(data, vec![10, 20, 30]);

        // for-buffer with null pointer & positive len traps cleanly
        assert_eq!(sum_fn(std::ptr::null(), 4), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_INDEX);

        // Empty buffer with null pointer returns 0 with no error
        assert_eq!(sum_fn(std::ptr::null(), 0), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
    }

    #[test]
    fn traps_on_div_zero_and_min_div_neg_one() {
        let src = r#"
def safe_div(a: int, b: int) -> int:
    return a // b

def safe_mod(a: int, b: int) -> int:
    return a % b
"#;
        let engine = compile_source(src, "div.py").expect("compile");
        let div_fn: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("safe_div").unwrap()) };
        let mod_fn: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("safe_mod").unwrap()) };

        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(div_fn(10, 0), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);

        assert_eq!(mod_fn(10, 0), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);

        assert_eq!(div_fn(i64::MIN, -1), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_OVERFLOW);

        assert_eq!(mod_fn(i64::MIN, -1), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_OVERFLOW);
    }

    #[test]
    fn guards_range_step_zero_and_signed_wraparound() {
        let src = r#"
def count_range(start: int, stop: int, step: int) -> int:
    c = 0
    for i in range(start, stop, step):
        c += 1
    return c
"#;
        let engine = compile_source(src, "range.py").expect("compile");
        let f: extern "C" fn(i64, i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("count_range").unwrap()) };

        // step == 0 traps immediately instead of infinite looping
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(f(0, 10, 0), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_RANGE_STEP);

        // Signed wraparound near i64::MAX exits cleanly after 1 iteration
        assert_eq!(f(i64::MAX - 2, i64::MAX, 5), 1);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
    }

    #[test]
    fn rejects_bad_signatures_branch_uninit_and_deep_ast() {
        // Unsupported *args, defaults, None param, duplicate params/functions
        assert!(compile_source("def f(*args) -> int:\n    return 0\n", "t.py").is_err());
        assert!(compile_source("def f(x: int = 1) -> int:\n    return x\n", "t.py").is_err());
        assert!(compile_source("def f(x: None) -> int:\n    return 0\n", "t.py").is_err());
        assert!(compile_source("def f(x: int, x: int) -> int:\n    return x\n", "t.py").is_err());
        assert!(compile_source(
            "def f(x: int) -> int:\n    return x\ndef f(x: int) -> int:\n    return x\n",
            "t.py"
        )
        .is_err());

        // Branch-local uninitialized variable rejected cleanly
        let branch_uninit = "def f(c: int) -> int:\n    if c > 0:\n        x = 1\n    return x\n";
        assert!(compile_source(branch_uninit, "t.py").is_err());

        // UTF-8 mid-character offset never panics
        let (line, col) = crate::types::offset_to_line_col("def f(): # \u{1F600}\n    return 1\n", 13);
        assert_eq!(line, 1);
        assert!(col >= 1);

        // Deeply nested expression rejected by AST depth cap instead of stack overflow
        let deep = format!(
            "def f(x: int) -> int:\n    return {}x{}\n",
            "(".repeat(300),
            ")".repeat(300)
        );
        // Note: rustpython-parser parses parens without Expr nesting; use unary `-` chain for true AST depth.
        let deep_unary = format!("def f(x: int) -> int:\n    return {}x\n", "-".repeat(300));
        let _ = deep;
        let err = compile_source(&deep_unary, "deep.py").err().expect("depth error");
        assert!(err.iter().any(|d| d.code == "PYOPT-DEPTH01"));

        // Buffer return type rejected cleanly (MEDIUM-01)
        let buf_ret = "def f(xs: list[int]) -> list[int]:\n    return xs\n";
        let err_ret = compile_source(buf_ret, "bufret.py").err().expect("buf return err");
        assert!(err_ret.iter().any(|d| d.code == "PYOPT-SIG05"));

        // Loop else clauses rejected cleanly (PYOPT-CTL03)
        let for_else = "def f(n: int) -> int:\n    for i in range(n):\n        pass\n    else:\n        return 1\n    return 0\n";
        let err_fe = compile_source(for_else, "fe.py").err().expect("for-else err");
        assert!(err_fe.iter().any(|d| d.code == "PYOPT-CTL03"));

        let while_else = "def f(n: int) -> int:\n    while n > 0:\n        n -= 1\n    else:\n        return 1\n    return 0\n";
        let err_we = compile_source(while_else, "we.py").err().expect("while-else err");
        assert!(err_we.iter().any(|d| d.code == "PYOPT-CTL03"));
    }

    #[test]
    fn propagates_callee_trap_without_continuing_caller() {
        let src = r#"
def inner(a: int, b: int) -> int:
    return a // b

def outer(xs: list[int], a: int, b: int) -> int:
    v = inner(a, b)
    xs[0] = 999
    return v + 1
"#;
        let engine = compile_source(src, "prop.py").expect("compile");
        let outer_fn: extern "C" fn(*mut i64, i64, i64, i64) -> i64 =
            unsafe { mem::transmute(engine.get_fn_ptr("outer").unwrap()) };

        let mut data = vec![42i64];
        pyoptc_rt::pyopt_rt_clear_error();
        let res = outer_fn(data.as_mut_ptr(), 1, 10, 0);
        assert_eq!(res, 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);
        // Caller must NOT have executed `xs[0] = 999` after `inner` trapped.
        assert_eq!(data[0], 42);
    }

    #[test]
    fn traps_on_unbounded_recursion_and_short_circuits_ifexp_and_mangles_symbols() {
        // 1. Unbounded recursion traps with RT_ERR_RECURSION instead of SIGSEGV
        let rec_src = r#"
def recurse(n: int) -> int:
    return recurse(n + 1)
"#;
        let rec_eng = compile_source(rec_src, "rec.py").expect("compile rec");
        let rec_fn: extern "C" fn(i64) -> i64 =
            unsafe { mem::transmute(rec_eng.get_fn_ptr("recurse").unwrap()) };
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(rec_fn(0), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_RECURSION);

        // 2. IfExp short-circuits untaken branch (no ZeroDivisionError or IndexError)
        let ifexp_src = r#"
def safe_div_guard(a: int, b: int) -> int:
    return a // b if b != 0 else -1

def safe_idx_guard(xs: list[int], i: int) -> int:
    return xs[i] if 0 <= i < len(xs) else -99
"#;
        let if_eng = compile_source(ifexp_src, "ifexp.py").expect("compile ifexp");
        let sdiv: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(if_eng.get_fn_ptr("safe_div_guard").unwrap()) };
        let sidx: extern "C" fn(*const i64, i64, i64) -> i64 =
            unsafe { mem::transmute(if_eng.get_fn_ptr("safe_idx_guard").unwrap()) };
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(sdiv(10, 0), -1);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
        assert_eq!(sdiv(10, 2), 5);

        let arr = [7i64, 8, 9];
        assert_eq!(sidx(arr.as_ptr(), 3, 99), -99);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
        assert_eq!(sidx(arr.as_ptr(), 3, 1), 8);

        // 3. User function named `pyopt_pow_i64` does not collide with runtime `**` helper
        let sym_src = r#"
def pyopt_pow_i64(a: int, b: int) -> int:
    return (a ** b) + 1
"#;
        let sym_eng = compile_source(sym_src, "sym.py").expect("compile sym");
        let sym_fn: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(sym_eng.get_fn_ptr("pyopt_pow_i64").unwrap()) };
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(sym_fn(2, 5), 33);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
    }

    #[test]
    fn short_circuits_chained_compare_and_single_eval_augassign() {
        let src = r#"
def safe_chain(xs: list[int], i: int) -> bool:
    return 0 <= i < xs[i]

def bump_and_idx(counter: list[int]) -> int:
    counter[0] = counter[0] + 1
    return 0

def aug_once(xs: list[int], counter: list[int]) -> None:
    xs[bump_and_idx(counter)] += 5
"#;
        let engine = compile_source(src, "chain.py").expect("compile chain");
        let chain_fn: extern "C" fn(*const i64, i64, i64) -> i8 =
            unsafe { mem::transmute(engine.get_fn_ptr("safe_chain").unwrap()) };
        let aug_fn: extern "C" fn(*mut i64, i64, *mut i64, i64) =
            unsafe { mem::transmute(engine.get_fn_ptr("aug_once").unwrap()) };

        let mut xs = vec![10i64, 20];
        // i = -99 must short-circuit `0 <= i` and NOT evaluate `xs[-99]`
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(chain_fn(xs.as_ptr(), 2, -99), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
        assert_eq!(chain_fn(xs.as_ptr(), 2, 1), 1);

        // AugAssign evaluates `bump_and_idx(counter)` exactly ONCE
        let mut counter = vec![0i64];
        aug_fn(xs.as_mut_ptr(), 2, counter.as_mut_ptr(), 1);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
        assert_eq!(xs[0], 15);
        assert_eq!(counter[0], 1);
    }

    #[test]
    fn widens_ifexp_bool_and_int_symmetrically() {
        let src = r#"
def choose(cond: bool, x: int) -> int:
    return True if cond else x
"#;
        let eng = compile_source(src, "ifexp_widen.py").expect("compile ifexp_widen");
        let f: extern "C" fn(i8, i64) -> i64 =
            unsafe { mem::transmute(eng.get_fn_ptr("choose").unwrap()) };
        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(f(1, 42), 1);
        assert_eq!(f(0, 42), 42);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);

        let void_src = r#"
def noop() -> None:
    return

def bad_ifexp(c: bool) -> int:
    return noop() if c else 1
"#;
        assert!(compile_source(void_src, "void_ifexp.py").is_err());
    }

    #[test]
    fn isolates_range_counter_from_loop_var_reassignment() {
        let src = r#"
def range_reassign(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
        i = 0
    return total
"#;
        let eng = compile_source(src, "range_reassign.py").expect("compile");
        let f: extern "C" fn(i64) -> i64 =
            unsafe { mem::transmute(eng.get_fn_ptr("range_reassign").unwrap()) };
        pyoptc_rt::pyopt_rt_clear_error();
        // 0 + 1 + 2 + 3 + 4 == 10 (would infinite-loop if `i = 0` mutated induction counter)
        assert_eq!(f(5), 10);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
    }

    #[test]
    fn traps_on_neg_pow_float_div_zero_and_deterministic_shifts() {
        let src = r#"
def ipow(a: int, b: int) -> int:
    return a ** b

def fdiv(a: float, b: float) -> float:
    return a / b

def ffdiv(a: float, b: float) -> float:
    return a // b

def shl(a: int, b: int) -> int:
    return a << b

def shr(a: int, b: int) -> int:
    return a >> b
"#;
        let eng = compile_source(src, "phase2.py").expect("compile phase2");
        let ipow: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(eng.get_fn_ptr("ipow").unwrap()) };
        let fdiv: extern "C" fn(f64, f64) -> f64 =
            unsafe { mem::transmute(eng.get_fn_ptr("fdiv").unwrap()) };
        let ffdiv: extern "C" fn(f64, f64) -> f64 =
            unsafe { mem::transmute(eng.get_fn_ptr("ffdiv").unwrap()) };
        let shl: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(eng.get_fn_ptr("shl").unwrap()) };
        let shr: extern "C" fn(i64, i64) -> i64 =
            unsafe { mem::transmute(eng.get_fn_ptr("shr").unwrap()) };

        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(ipow(2, -1), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_VALUE);
        assert_eq!(ipow(0, -1), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);

        assert_eq!(fdiv(1.0, 0.0), 0.0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);
        assert_eq!(fdiv(1.0, -0.0), 0.0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);
        assert_eq!(ffdiv(1.0, 0.0), 0.0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_ZERO_DIV);
        assert_eq!(ffdiv(-7.0, 2.0), -4.0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);

        assert_eq!(shl(1, -1), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_VALUE);
        assert_eq!(shr(8, -1), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_VALUE);
        assert_eq!(shl(1, 64), 0);
        assert_eq!(shr(8, 100), 0);
        assert_eq!(shr(-8, 100), -1);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);
    }

    #[test]
    fn traps_on_float_to_int_nan_and_overflow() {
        let src = r#"
def to_i(x: float) -> int:
    return int(x)
"#;
        let eng = compile_source(src, "f2i.py").expect("compile f2i");
        let to_i: extern "C" fn(f64) -> i64 =
            unsafe { mem::transmute(eng.get_fn_ptr("to_i").unwrap()) };

        pyoptc_rt::pyopt_rt_clear_error();
        assert_eq!(to_i(-3.9), -3);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_NONE);

        assert_eq!(to_i(f64::NAN), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_VALUE);

        assert_eq!(to_i(f64::INFINITY), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_OVERFLOW);

        assert_eq!(to_i(f64::NEG_INFINITY), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_OVERFLOW);

        assert_eq!(to_i(1e20), 0);
        assert_eq!(pyoptc_rt::pyopt_rt_take_error(), pyoptc_rt::RT_ERR_OVERFLOW);
    }
}
